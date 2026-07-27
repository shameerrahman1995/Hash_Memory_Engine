#!/usr/bin/env python3
"""Deliverable B — concurrency / throughput benchmark for the Hash Memory Engine.

Builds ONE engine at a fixed N (default 50000) with the fast deterministic
hashing embedder (rerank_backend='int8', binary_bits=256), finalizes it, then
drives concurrent queries through a ``concurrent.futures.ThreadPoolExecutor``.

Two sweeps are run:

  1. worker counts (1,4,8,16) — submit a fixed --total queries, measure the
     WALL-CLOCK time and report MEASURED QPS = total / walltime (NOT derived
     from mean latency), per-request p50/p95/p99 latency, error rate and peak
     RSS.
  2. concurrency / in-flight users (1,10,50,100) — the same measurement with
     that many worker threads in flight.

HONESTY NOTE (printed and stored in the JSON): Python has a GIL.  numpy's BLAS
and (when used) faiss release the GIL during the heavy search math, so threaded
queries get *some* real parallelism.  But the pure-Python glue in the query
path — dedup maps, candidate/result building, SQLite text fetch — is serialised
by the GIL.  So measured QPS will rise with a few workers and then PLATEAU; do
NOT expect linear scaling.  This script reports the REAL curve so you can see
where it flattens.

Scale benchmarks use the FAST hashing embedder on purpose: scale is about
system behaviour (throughput / latency / RAM / stability), not semantic
quality, which Sprint 2 already validated.

Runnable both as a script and as ``python -m scripts.concurrency_test``.
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import random
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

# Make `hme` importable when run as a bare script (python scripts/concurrency_test.py).
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
_SRC = os.path.join(_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from hme import HashMemoryEngine, Config  # noqa: E402
from hme.eval.environment import rss_bytes, capture_environment  # noqa: E402

# psutil is optional; fall back to os.getloadavg() if it is not importable.
try:
    import psutil  # type: ignore

    _HAS_PSUTIL = True
except Exception:  # pragma: no cover - depends on environment
    psutil = None
    _HAS_PSUTIL = False


# --------------------------------------------------------------------------- #
# Synthetic corpus.  scripts/scale_test.py (Deliverable A) may not exist yet,
# so we try to reuse its make_corpus and otherwise define a local one that
# matches the SPRINT3 contract: each doc embeds a UNIQUE needle token.
# --------------------------------------------------------------------------- #
try:  # pragma: no cover - only taken when Deliverable A is present
    from scripts.scale_test import make_corpus as _imported_make_corpus  # type: ignore

    def make_corpus(n, seed=0):
        return _imported_make_corpus(n, seed=seed)

    _CORPUS_SOURCE = "scripts.scale_test.make_corpus"
except Exception:
    _CORPUS_SOURCE = "local make_corpus (scale_test not importable)"

    _FILLER_WORDS = (
        "system memory index vector hash chunk compress retrieve embed token "
        "document corpus signal payload latency throughput cache buffer stream "
        "cluster shard replica gradient tensor matrix cosine hamming rerank"
    ).split()

    def make_corpus(n, seed=0):
        """Yield ``n`` synthetic ``(doc_id, title, text)`` triples.

        Each document contains a UNIQUE needle token ``needle{i}`` plus a
        deterministic block of filler so chunks are non-trivial and dedup does
        not collapse them.
        """
        rng = random.Random(seed)
        for i in range(n):
            filler = " ".join(rng.choice(_FILLER_WORDS) for _ in range(40))
            text = (
                "Document number {i}. The unique marker for this record is "
                "needle{i}. Context follows: {filler}. End of record {i} with "
                "marker needle{i} repeated for retrieval.".format(i=i, filler=filler)
            )
            yield ("doc%d" % i, "Doc %d" % i, text)


def guard_sqlite_with_lock(engine):
    """Serialise the metadata store's SQLite access with a single lock.

    The engine deliberately keeps ONE sqlite3 connection (see MetadataStore:
    "access is otherwise single-threaded").  A single sqlite3 connection is NOT
    safe for genuinely concurrent use from multiple threads — concurrent
    ``execute`` on it segfaults the interpreter.  A real deployment would use a
    connection pool / per-request connection; here we honour the "ONE engine"
    contract by wrapping the read methods in a lock.

    This is itself part of the GIL-honesty story: the SQLite text-fetch glue is
    SERIALISED, so it cannot scale with threads even though the numpy search
    math (which releases the GIL) can.
    """
    md = engine.metadata
    lock = threading.Lock()
    for name in ("get_chunks_by_rows", "get_blob", "get_text", "get_chunk"):
        orig = getattr(md, name, None)
        if orig is None:
            continue

        def _wrap(fn):
            @functools.wraps(fn)
            def guarded(*args, **kwargs):
                with lock:
                    return fn(*args, **kwargs)
            return guarded

        setattr(md, name, _wrap(orig))
    return lock


def build_query_pool(n_docs, pool_size, seed=1234):
    """Build ~``pool_size`` queries, each hitting a KNOWN needle in the corpus."""
    rng = random.Random(seed)
    ids = [rng.randrange(n_docs) for _ in range(pool_size)]
    return ["needle%d" % i for i in ids]


# --------------------------------------------------------------------------- #
# CPU utilisation sampler.
# --------------------------------------------------------------------------- #
class CpuSampler:
    """Measure CPU utilisation across a run.

    Uses ``psutil.cpu_percent`` (system-wide, averaged over the interval) when
    psutil is importable; otherwise falls back to the 1-minute load average via
    ``os.getloadavg()``.  Records which method was used.
    """

    def __init__(self):
        self.method = "psutil.cpu_percent" if _HAS_PSUTIL else "os.getloadavg"

    def start(self):
        if _HAS_PSUTIL:
            # Prime the internal counters; the next call returns % since now.
            psutil.cpu_percent(interval=None)
        else:
            try:
                self._load_start = os.getloadavg()[0]
            except (OSError, AttributeError):
                self._load_start = None

    def stop(self):
        if _HAS_PSUTIL:
            return {"method": self.method, "cpu_percent": psutil.cpu_percent(interval=None)}
        try:
            load = os.getloadavg()[0]
        except (OSError, AttributeError):
            load = None
        return {"method": self.method, "loadavg_1m": load}


# --------------------------------------------------------------------------- #
# Latency helpers.
# --------------------------------------------------------------------------- #
def _percentile(sorted_vals, pct):
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = k - lo
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac


def run_load(engine, query_pool, total, workers, top_k, mode, candidates):
    """Submit ``total`` queries across ``workers`` threads; measure wall clock.

    Returns a dict with measured QPS (total/walltime), p50/p95/p99 latency (ms),
    error rate, peak RSS during the run and CPU utilisation.
    """
    latencies = []
    lat_lock = threading.Lock()
    errors = 0
    err_lock = threading.Lock()

    # Pre-pick the queries so query selection is not part of the timed section.
    picks = [query_pool[i % len(query_pool)] for i in range(total)]

    def one_query(q):
        nonlocal errors
        t0 = time.perf_counter()
        try:
            engine.search(q, top_k=top_k, mode=mode, candidates=candidates)
            ms = (time.perf_counter() - t0) * 1000.0
            with lat_lock:
                latencies.append(ms)
        except Exception:
            with err_lock:
                errors += 1

    sampler = CpuSampler()
    peak_rss = rss_bytes()
    sampler.start()
    wall_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(one_query, q) for q in picks]
        # Sample RSS as work completes so we catch the peak during the run.
        done = 0
        for _ in as_completed(futures):
            done += 1
            if done % max(1, total // 8) == 0:
                cur = rss_bytes()
                if cur > peak_rss:
                    peak_rss = cur
    walltime = time.perf_counter() - wall_start
    cpu = sampler.stop()
    cur = rss_bytes()
    if cur > peak_rss:
        peak_rss = cur

    latencies.sort()
    measured_qps = total / walltime if walltime > 0 else 0.0
    return {
        "workers": workers,
        "total": total,
        "walltime_s": walltime,
        "measured_qps": measured_qps,
        "p50_ms": _percentile(latencies, 50),
        "p95_ms": _percentile(latencies, 95),
        "p99_ms": _percentile(latencies, 99),
        "mean_ms": statistics.fmean(latencies) if latencies else 0.0,
        "errors": errors,
        "error_rate": errors / total if total else 0.0,
        "peak_rss_mb": peak_rss / (1024 * 1024),
        "cpu": cpu,
    }


def _parse_int_list(s):
    return [int(x) for x in s.split(",") if x.strip()]


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Concurrency / throughput benchmark (Sprint 3 Deliverable B)."
    )
    parser.add_argument("--n", type=int, default=50000, help="corpus size (docs)")
    parser.add_argument("--total", type=int, default=2000,
                        help="queries submitted per run")
    parser.add_argument("--workers", type=str, default="1,4,8,16",
                        help="worker-count sweep (comma-separated)")
    parser.add_argument("--users", type=str, default="1,10,50,100",
                        help="in-flight concurrency sweep (comma-separated)")
    parser.add_argument("--pool", type=int, default=500, help="query pool size")
    parser.add_argument("--backend", type=str, default="hashing",
                        help="embedding backend (default hashing)")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--candidates", type=int, default=100)
    parser.add_argument("--mode", type=str, default="binary_rerank")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default="results/concurrency.json")
    args = parser.parse_args(argv)

    workers_sweep = _parse_int_list(args.workers)
    users_sweep = _parse_int_list(args.users)

    print("=" * 84)
    print("HASH MEMORY ENGINE — CONCURRENCY / THROUGHPUT (Sprint 3 Deliverable B)")
    print("=" * 84)
    print("Embedder: %s (FAST deterministic hashing — scale is about SYSTEM behaviour,"
          % args.backend)
    print("          not semantic quality, which Sprint 2 already validated).")
    print("Corpus generator: %s" % _CORPUS_SOURCE)
    print()

    # ------------------------------------------------------------------ build
    cfg = Config(
        store_dir=":memory:",
        embedding_backend=args.backend,
        rerank_backend="int8",
        binary_bits=256,
        first_stage_candidates=args.candidates,
        default_mode=args.mode,
    )
    engine = HashMemoryEngine(cfg)

    rss_before = rss_bytes()
    t0 = time.perf_counter()
    ing = engine.ingest_documents(make_corpus(args.n, seed=args.seed))
    ingest_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    engine.finalize()
    finalize_s = time.perf_counter() - t1
    rss_after_build = rss_bytes()

    print("Built engine: N=%d docs, %d chunks (%d unique), ingest %.1fs (%.0f docs/s), "
          "finalize %.2fs"
          % (args.n, ing.chunks_seen, ing.unique_chunks, ingest_s,
             args.n / ingest_s if ingest_s else 0.0, finalize_s))
    stats = engine.stats()
    print("Storage: total %.1f MB (rerank_store %.1f MB, binary %.1f MB); RSS after build %.0f MB"
          % (stats["total_system_bytes"] / 1e6,
             stats["rerank_store_bytes"] / 1e6,
             stats["binary_index_bytes"] / 1e6,
             rss_after_build / 1e6))
    print()

    # The engine keeps a single sqlite3 connection that is not safe for
    # concurrent use; serialise its read methods with a lock so the benchmark
    # does not segfault (and so the SQLite text-fetch glue is honestly measured
    # as a serialised, GIL-bound section).
    guard_sqlite_with_lock(engine)

    query_pool = build_query_pool(args.n, args.pool, seed=args.seed + 1)

    # Warm up: JIT the numpy paths / fill caches so the first timed run is fair.
    for q in query_pool[:20]:
        engine.search(q, top_k=args.top_k, mode=args.mode, candidates=args.candidates)

    cpu_method = "psutil.cpu_percent" if _HAS_PSUTIL else "os.getloadavg (1m load avg)"
    print("CPU-utilisation method: %s" % cpu_method)
    print()

    gil_note = (
        "GIL / threading honesty: Python has a Global Interpreter Lock. numpy's "
        "BLAS (and faiss, when used) RELEASE the GIL during the heavy search "
        "math, so threaded queries get SOME real parallelism. But the pure-"
        "Python glue in the query path (dedup maps, candidate/result building, "
        "SQLite text fetch) is SERIALISED by the GIL. On top of that, the "
        "engine's single sqlite3 connection is not concurrency-safe, so this "
        "harness wraps its read methods in a lock — the SQLite text-fetch is "
        "therefore an EXPLICITLY serialised section. Expect measured QPS to "
        "rise with a few workers and then PLATEAU — not linear scaling. The "
        "curve below is the REAL measured throughput."
    )
    print(gil_note)
    print()

    # ------------------------------------------------------------ worker sweep
    print("-" * 84)
    print("SWEEP 1 — worker counts (submit --total=%d queries each)" % args.total)
    print("-" * 84)
    header = ("%-9s %-14s %-9s %-9s %-9s %-8s %-12s" %
              ("workers", "measured QPS", "p50 ms", "p95 ms", "p99 ms",
               "error%", "peak RAM MB"))
    print(header)
    print("-" * len(header))
    worker_results = []
    for w in workers_sweep:
        r = run_load(engine, query_pool, args.total, w, args.top_k, args.mode,
                     args.candidates)
        worker_results.append(r)
        print("%-9d %-14.1f %-9.2f %-9.2f %-9.2f %-8.2f %-12.1f"
              % (r["workers"], r["measured_qps"], r["p50_ms"], r["p95_ms"],
                 r["p99_ms"], r["error_rate"] * 100.0, r["peak_rss_mb"]))
    print()

    # ------------------------------------------------------------- users sweep
    print("-" * 84)
    print("SWEEP 2 — concurrency / in-flight users (submit --total=%d queries each)"
          % args.total)
    print("-" * 84)
    header2 = ("%-9s %-14s %-9s %-9s %-9s" %
               ("users", "measured QPS", "p50 ms", "p95 ms", "p99 ms"))
    print(header2)
    print("-" * len(header2))
    user_results = []
    for u in users_sweep:
        r = run_load(engine, query_pool, args.total, u, args.top_k, args.mode,
                     args.candidates)
        user_results.append(r)
        print("%-9d %-14.1f %-9.2f %-9.2f %-9.2f"
              % (r["workers"], r["measured_qps"], r["p50_ms"], r["p95_ms"],
                 r["p99_ms"]))
    print()

    # ------------------------------------------------------- scaling finding
    base = worker_results[0]["measured_qps"] if worker_results else 0.0
    best = max((r["measured_qps"] for r in worker_results), default=0.0)
    best_w = max(worker_results, key=lambda r: r["measured_qps"])["workers"] \
        if worker_results else 0
    if base > 0:
        speedup = best / base
        finding = (
            "Scaling: 1 worker -> %.0f QPS; best %.0f QPS at %d workers "
            "(%.2fx). " % (base, best, best_w, speedup)
        )
        if speedup >= 1.5:
            finding += ("QPS DOES rise materially with more workers — the GIL is "
                        "released enough during numpy search math to give real "
                        "parallelism, though it is sub-linear.")
        elif speedup >= 1.15:
            finding += ("QPS rises modestly then plateaus — some GIL-released "
                        "parallelism, but pure-Python glue caps the gain well "
                        "below linear.")
        else:
            finding += ("QPS effectively PLATEAUS — the GIL-bound pure-Python "
                        "glue dominates this workload, so extra threads add "
                        "little throughput (and can add latency).")
    else:
        finding = "Scaling: no successful 1-worker baseline recorded."
    print("=" * 84)
    print(finding)
    print("=" * 84)

    # -------------------------------------------------------------- write JSON
    out = {
        "deliverable": "B — concurrency / throughput",
        "config": {
            "n": args.n,
            "total": args.total,
            "workers_sweep": workers_sweep,
            "users_sweep": users_sweep,
            "pool": args.pool,
            "backend": args.backend,
            "rerank_backend": "int8",
            "binary_bits": 256,
            "mode": args.mode,
            "top_k": args.top_k,
            "candidates": args.candidates,
            "seed": args.seed,
        },
        "corpus_source": _CORPUS_SOURCE,
        "embedder_note": ("FAST deterministic hashing embedder; scale measures "
                          "system throughput/latency/RAM, not semantic quality."),
        "build": {
            "chunks_seen": ing.chunks_seen,
            "unique_chunks": ing.unique_chunks,
            "ingest_s": ingest_s,
            "finalize_s": finalize_s,
            "rss_before_build_mb": rss_before / (1024 * 1024),
            "rss_after_build_mb": rss_after_build / (1024 * 1024),
            "stats": stats,
        },
        "cpu_utilisation_method": cpu_method,
        "gil_note": gil_note,
        "scaling_finding": finding,
        "worker_sweep": worker_results,
        "user_sweep": user_results,
        "environment": capture_environment(engine),
    }
    out_path = args.out if os.path.isabs(args.out) else os.path.join(_ROOT, args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=2)
    print("Wrote %s" % out_path)

    engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
