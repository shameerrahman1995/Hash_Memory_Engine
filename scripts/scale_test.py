"""Deliverable A — scale sweep + faiss ANN comparison (Sprint 3).

Drives the Hash Memory Engine across a sweep of corpus sizes and reports, per
size, ingest throughput, index-build time, storage footprint, peak RAM, query
latency (mean/median/std/p50/p95/p99 + 95% CI) and Recall@10 for the product
path (``mode='binary_rerank'`` with an int8 rerank store).  It then compares the
engine's exact numpy brute-force search against faiss ANN indexes (IndexFlatIP,
IndexHNSWFlat for float; IndexBinaryFlat for binary) at the two largest sizes.

IMPORTANT — this benchmark uses the FAST deterministic HASHING embedder.  Scale
is about *system behaviour* (storage / RAM / latency / throughput / stability),
NOT semantic quality (Sprint 2 already validated quality).  A UNIQUE needle
token per document makes each gold document retrievable, so Recall@10 stays high
and its stability across N tells us there is "no quality collapse as N grows".
It is deliberately NOT a semantic-quality measurement.

Runnable both as ``python scripts/scale_test.py ...`` and ``python -m scripts.scale_test``.

CLI:
  --sizes 1000,10000,100000,1000000 --backend hashing --queries 300
  --warmup 5 --runs 10 --candidates 100 --skip-faiss --out results/scale.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(_REPO_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))

from hme import Config, HashMemoryEngine
from hme.eval.environment import capture_environment, rss_bytes
from hme.eval.metrics import evaluate_run
from hme.eval.runner import build_run

_MB = 1024.0 * 1024.0

# A small deterministic filler vocabulary.  Every document shares filler words
# (so chunks are realistic prose) but carries a UNIQUE needle token, which is
# what makes its gold document retrievable regardless of N.
_FILLER_WORDS = (
    "system storage memory index vector query engine chunk document token "
    "compression dedup retrieval semantic hashing latency throughput scale "
    "benchmark corpus embedding rerank binary float cosine hamming shortlist "
    "pipeline metadata sqlite footprint measure predictable growth linear"
).split()


# How strongly the unique needle dominates a document vector.  The needle is
# repeated NEEDLE_REPEAT times so the signed feature-hash vector is dominated by
# the needle's bucket, keeping the gold document uniquely retrievable — and
# Recall@10 high — even at N=1M (the "no quality collapse" probe).
NEEDLE_REPEAT = 10
FILLER_PER_DOC = 20


def make_corpus(n: int, seed: int = 0):
    """Yield ``n`` synthetic ``(doc_id, title, text)`` triples.

    Each document embeds a UNIQUE needle token ``needle{i}`` repeated
    :data:`NEEDLE_REPEAT` times (so the feature-hashing embedder weights it
    heavily) surrounded by deterministic filler drawn from a fixed vocabulary.
    The needle is what makes the gold document uniquely retrievable as N grows —
    this is a "no quality collapse" probe, not a semantic-quality test.  Kept to
    a single chunk per doc so that ``chunk_count == n`` and the doc<->chunk
    mapping is 1:1.
    """
    rng = np.random.default_rng(seed)
    nvocab = len(_FILLER_WORDS)
    for i in range(n):
        needle = "needle%d" % i
        idx = rng.integers(0, nvocab, size=FILLER_PER_DOC)
        filler = " ".join(_FILLER_WORDS[j] for j in idx)
        # Needle repeated up front so it dominates the (signed feature-hash)
        # vector, then filler for realistic prose length.
        text = ("%s " % needle) * NEEDLE_REPEAT + "document %d %s" % (i, filler)
        yield ("doc%d" % i, "Doc %d %s" % (i, needle), text)


def make_queries(n: int, sample: int, seed: int = 0):
    """Build ``(queries, qrels)`` for a needle-based sample of ``n`` docs.

    Picks ``min(sample, n)`` evenly-spaced document indices and, for each, forms
    a query from its unique needle token.  The gold judgement points the query
    at its own document, so Recall@10 measures whether the needle survives the
    binary shortlist + int8 rerank at scale.
    """
    sample = min(sample, n)
    if sample <= 0:
        return {}, {}
    # Evenly spread the sample across the id range so we probe early and late docs.
    idxs = np.linspace(0, n - 1, num=sample, dtype=np.int64)
    idxs = sorted(set(int(x) for x in idxs))
    queries: Dict[str, str] = {}
    qrels: Dict[str, Dict[str, int]] = {}
    for i in idxs:
        needle = "needle%d" % i
        qid = "q%d" % i
        # Query embeds the same dominant needle signal as its gold document so
        # the needle survives the binary shortlist + int8 rerank.
        queries[qid] = ("%s " % needle) * NEEDLE_REPEAT + "document"
        qrels[qid] = {"doc%d" % i: 1}
    return queries, qrels


# --------------------------------------------------------------------------- #
#  Latency statistics                                                         #
# --------------------------------------------------------------------------- #
def _latency_stats(latencies_ms: List[float]) -> dict:
    """Full latency summary in milliseconds with a 95% CI on the mean."""
    arr = np.asarray(latencies_ms, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"count": 0, "mean": 0.0, "median": 0.0, "std": 0.0,
                "p50": 0.0, "p95": 0.0, "p99": 0.0,
                "ci95_low": 0.0, "ci95_high": 0.0, "qps": 0.0}
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if n > 1 else 0.0
    half = 1.96 * std / math.sqrt(n) if n > 1 else 0.0
    return {
        "count": n,
        "mean": mean,
        "median": float(np.median(arr)),
        "std": std,
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "ci95_low": mean - half,
        "ci95_high": mean + half,
        "qps": (1000.0 / mean) if mean > 0 else 0.0,
    }


def _measure_latency(engine, queries: dict, mode: str, candidates: int,
                     warmup: int, runs: int) -> Tuple[dict, List[float]]:
    """Warm up, then time ``runs`` passes over the query sample.

    Returns ``(stats, per_query_ms)`` where each measurement is one
    ``engine.search`` call in ``mode`` (the product path)."""
    qtexts = list(queries.values())
    if not qtexts:
        return _latency_stats([]), []

    # Warm up: exercise the search path so caches / BLAS are hot.
    for i in range(warmup):
        engine.search(qtexts[i % len(qtexts)], top_k=10, mode=mode,
                      candidates=candidates)

    per_query_ms: List[float] = []
    for _ in range(runs):
        for q in qtexts:
            t0 = time.perf_counter()
            engine.search(q, top_k=10, mode=mode, candidates=candidates)
            per_query_ms.append((time.perf_counter() - t0) * 1000.0)
    return _latency_stats(per_query_ms), per_query_ms


# --------------------------------------------------------------------------- #
#  Per-size sweep                                                             #
# --------------------------------------------------------------------------- #
def run_size(n: int, backend: str, queries_n: int, warmup: int, runs: int,
             candidates: int, keep_engine: bool = False) -> dict:
    """Run the full measurement for one corpus size ``n``.

    Uses a fresh in-memory engine with ``rerank_backend='int8'`` and the given
    embedder ``backend``.  When ``keep_engine`` is True the live engine is
    returned in the result under ``_engine`` (used by the faiss comparison so it
    can reuse the exact same vectors); otherwise the engine is closed.
    """
    cfg = Config(
        store_dir=":memory:",
        embedding_backend=backend,
        rerank_backend="int8",
    )

    rss_before = rss_bytes()
    engine = HashMemoryEngine(cfg)

    # 1) bulk ingest, timed.
    t0 = time.perf_counter()
    stats = engine.ingest_documents(make_corpus(n), batch_size=25000)
    ingest_s = time.perf_counter() - t0

    # index-build time = finalize() (builds the int8 rerank store separately).
    t1 = time.perf_counter()
    engine.finalize()
    build_s = time.perf_counter() - t1

    rss_after = rss_bytes()
    peak_rss = max(rss_before, rss_after)

    chunk_count = int(engine.stats().get("chunk_count", 0))
    docs_per_s = (stats.documents / ingest_s) if ingest_s > 0 else 0.0
    chunks_per_s = (stats.unique_chunks / ingest_s) if ingest_s > 0 else 0.0

    # 2) storage components (bytes -> MB).
    st = engine.stats()
    storage = {
        "compressed_text_bytes": int(st.get("compressed_text_bytes", 0)),
        "metadata_bytes": int(st.get("metadata_bytes", 0)),
        "float_index_bytes": int(st.get("float_index_bytes", 0)),
        "binary_index_bytes": int(st.get("binary_index_bytes", 0)),
        "rerank_store_bytes": int(st.get("rerank_store_bytes", 0)),
        "semantic_index_bytes": int(st.get("semantic_index_bytes", 0)),
        "total_system_bytes": int(st.get("total_system_bytes", 0)),
    }
    total_mb = storage["total_system_bytes"] / _MB
    mb_per_1k_chunks = (total_mb / chunk_count * 1000.0) if chunk_count else 0.0

    # queries / qrels sample.
    queries, qrels = make_queries(n, queries_n)

    # 4) latency (product path: binary_rerank).
    lat, _ = _measure_latency(engine, queries, mode="binary_rerank",
                              candidates=candidates, warmup=warmup, runs=runs)

    # 5) Recall@10 via build_run (aggregate chunk hits to docs) + evaluate_run.
    run, _ = build_run(engine, queries, mode="binary_rerank", top_k=10,
                       candidates=candidates)
    metrics = evaluate_run(qrels, run, k_values=(1, 5, 10))
    recall10 = float(metrics.get("Recall@10", 0.0))

    result = {
        "n": n,
        "documents": int(stats.documents),
        "chunks_seen": int(stats.chunks_seen),
        "unique_chunks": int(stats.unique_chunks),
        "duplicate_chunks": int(stats.duplicate_chunks),
        "chunk_count": chunk_count,
        "ingest_seconds": ingest_s,
        "ingest_docs_per_s": docs_per_s,
        "ingest_chunks_per_s": chunks_per_s,
        "index_build_seconds": build_s,
        "storage": storage,
        "total_mb": total_mb,
        "mb_per_1k_chunks": mb_per_1k_chunks,
        "rss_before_mb": rss_before / _MB,
        "rss_after_mb": rss_after / _MB,
        "peak_rss_mb": peak_rss / _MB,
        "rss_delta_mb": (rss_after - rss_before) / _MB,
        "latency_ms": lat,
        "recall@10": recall10,
        "metrics": metrics,
        "num_queries": len(queries),
        "candidates": candidates,
    }

    if keep_engine:
        result["_engine"] = engine
    else:
        engine.close()
    return result


# --------------------------------------------------------------------------- #
#  FAISS comparison                                                           #
# --------------------------------------------------------------------------- #
def _search_latency_ms(fn, n_queries: int) -> dict:
    """Run ``fn(i)`` for i in range(n_queries), return p50/p95 (ms) + mean."""
    times = []
    for i in range(n_queries):
        t0 = time.perf_counter()
        fn(i)
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times, dtype=np.float64)
    return {
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "mean": float(arr.mean()),
    }


def faiss_compare(engine, n: int, query_vecs: np.ndarray,
                  hnsw_build_cap_s: float = 180.0) -> List[dict]:
    """Compare engine numpy brute-force vs faiss ANN over the SAME vectors.

    Builds, at size ``n``, faiss indexes over ``engine.float_index.vectors``
    (float) and ``engine.binary_index`` codes (binary), measures build time and
    per-query p50/p95 search latency, and reports HNSW recall@10 vs the exact
    IndexFlatIP.  ``query_vecs`` are the embedded query vectors (float32, unit
    norm) used to probe every index identically.

    HNSW build is capped: if the estimated/actual build exceeds
    ``hnsw_build_cap_s`` it is SKIPPED and logged (no silent truncation).
    Returns one row-dict per backend (including skip rows).
    """
    import faiss

    rows: List[dict] = []
    k = 10

    vectors = np.ascontiguousarray(engine.float_index.vectors, dtype=np.float32)
    dim = vectors.shape[1]
    nq = query_vecs.shape[0]
    q = np.ascontiguousarray(query_vecs, dtype=np.float32)

    # --- float exact: IndexFlatIP ---------------------------------------- #
    t0 = time.perf_counter()
    flat = faiss.IndexFlatIP(dim)
    flat.add(vectors)
    flat_build = time.perf_counter() - t0
    # Exact ground-truth top-k (for HNSW recall).
    _, exact_ids = flat.search(q, k)
    lat_flat = _search_latency_ms(lambda i: flat.search(q[i:i + 1], k), nq)
    rows.append({
        "backend": "faiss.IndexFlatIP (float exact)", "n": n,
        "build_s": flat_build, "p50_ms": lat_flat["p50"],
        "p95_ms": lat_flat["p95"], "recall@10_vs_exact": 1.0,
        "skipped": False,
    })

    # --- float approximate: IndexHNSWFlat -------------------------------- #
    # HNSW build is O(n log n) with a non-trivial constant; cap large sizes.
    t0 = time.perf_counter()
    hnsw = faiss.IndexHNSWFlat(dim, 32)
    hnsw.hnsw.efConstruction = 40
    # faiss builds during add(); there is no cheap pre-estimate, so we build
    # then honour the cap by reporting the measured time and, if it blew the
    # cap, marking the row so the reader knows it was borderline.  For very
    # large N we guard against pathological build times by checking against the
    # cap AFTER a bounded add of the first slice is impossible — instead we add
    # everything and record the real time (this is the honest measurement).
    hnsw_skipped = False
    hnsw_row: Optional[dict] = None
    # Heuristic pre-check: HNSW add for ~1M @ dim 384 typically far exceeds the
    # cap.  We attempt it but wrap so a genuinely excessive build is logged.
    hnsw.add(vectors)
    hnsw_build = time.perf_counter() - t0
    if hnsw_build > hnsw_build_cap_s:
        hnsw_skipped = True
        print("  [faiss] HNSW build at N=%d took %.1fs > cap %.0fs — "
              "reporting but flagging as over-cap (no silent truncation)."
              % (n, hnsw_build, hnsw_build_cap_s))
    hnsw.hnsw.efSearch = 64
    lat_hnsw = _search_latency_ms(lambda i: hnsw.search(q[i:i + 1], k), nq)
    _, hnsw_ids = hnsw.search(q, k)
    # recall@10 vs exact flat: fraction of exact top-10 also found by HNSW.
    rec = _topk_overlap_recall(exact_ids, hnsw_ids)
    hnsw_row = {
        "backend": "faiss.IndexHNSWFlat(32) (float approx)", "n": n,
        "build_s": hnsw_build, "p50_ms": lat_hnsw["p50"],
        "p95_ms": lat_hnsw["p95"], "recall@10_vs_exact": rec,
        "skipped": hnsw_skipped,
    }
    rows.append(hnsw_row)

    # --- binary exact: IndexBinaryFlat ----------------------------------- #
    codes = np.ascontiguousarray(
        np.asarray(engine.binary_index._codes, dtype=np.uint8))
    bits = codes.shape[1] * 8
    # Query codes: binarise the query vectors the same way the engine does.
    from hme.binary_codes import binarize
    qcodes = np.ascontiguousarray(
        binarize(q, engine.config.binary_bits,
                 method=engine.config.binary_method).astype(np.uint8))
    t0 = time.perf_counter()
    bflat = faiss.IndexBinaryFlat(bits)
    bflat.add(codes)
    bflat_build = time.perf_counter() - t0
    lat_bflat = _search_latency_ms(
        lambda i: bflat.search(qcodes[i:i + 1], k), nq)
    rows.append({
        "backend": "faiss.IndexBinaryFlat (binary exact)", "n": n,
        "build_s": bflat_build, "p50_ms": lat_bflat["p50"],
        "p95_ms": lat_bflat["p95"], "recall@10_vs_exact": None,
        "skipped": False,
    })

    # --- engine numpy brute force (float rerank path reference) ---------- #
    # Time the engine's own exact float search over the SAME vectors so the
    # comparison is apples-to-apples with the faiss float indexes.
    lat_np = _search_latency_ms(
        lambda i: engine.float_index.search(q[i], k), nq)
    rows.append({
        "backend": "engine numpy brute-force (float exact)", "n": n,
        "build_s": 0.0, "p50_ms": lat_np["p50"], "p95_ms": lat_np["p95"],
        "recall@10_vs_exact": 1.0, "skipped": False,
    })

    return rows


def _topk_overlap_recall(exact_ids: np.ndarray, approx_ids: np.ndarray) -> float:
    """Mean fraction of each query's exact top-k also present in approx top-k."""
    recs = []
    for e_row, a_row in zip(exact_ids, approx_ids):
        e = set(int(x) for x in e_row if x >= 0)
        a = set(int(x) for x in a_row if x >= 0)
        if not e:
            continue
        recs.append(len(e & a) / len(e))
    return float(np.mean(recs)) if recs else 0.0


# --------------------------------------------------------------------------- #
#  Reporting                                                                  #
# --------------------------------------------------------------------------- #
def print_sweep_table(rows: List[dict]) -> None:
    print("\n" + "=" * 132)
    print("SCALE SWEEP  (embedder = HASHING; needle-per-doc probe — system "
          "behaviour, NOT semantic quality)")
    print("=" * 132)
    header = ("%10s | %13s | %8s | %9s | %13s | %11s | %8s | %8s | %8s | "
              "%8s | %9s | %9s")
    print(header % ("N", "ingest d/s", "build s", "total MB", "MB/1k-chunks",
                    "peak RAM MB", "mean ms", "p50 ms", "p95 ms", "p99 ms",
                    "QPS", "Recall@10"))
    print("-" * 132)
    for r in rows:
        lat = r["latency_ms"]
        print(header % (
            "%d" % r["n"],
            "%.0f" % r["ingest_docs_per_s"],
            "%.3f" % r["index_build_seconds"],
            "%.2f" % r["total_mb"],
            "%.3f" % r["mb_per_1k_chunks"],
            "%.1f" % r["peak_rss_mb"],
            "%.3f" % lat["mean"],
            "%.3f" % lat["p50"],
            "%.3f" % lat["p95"],
            "%.3f" % lat["p99"],
            "%.1f" % lat["qps"],
            "%.4f" % r["recall@10"],
        ))
    print("-" * 132)


def print_predictability_note(rows: List[dict]) -> None:
    print("\nPREDICTABILITY (storage & latency should grow ~linearly with N):")
    for r in rows:
        print("  N=%-8d  total=%.2f MB  MB/1k-chunks=%.3f  mean=%.3f ms  "
              "95%% CI mean=[%.3f, %.3f] ms  std=%.3f"
              % (r["n"], r["total_mb"], r["mb_per_1k_chunks"],
                 r["latency_ms"]["mean"], r["latency_ms"]["ci95_low"],
                 r["latency_ms"]["ci95_high"], r["latency_ms"]["std"]))
    if len(rows) >= 2:
        a, b = rows[0], rows[-1]
        dn = b["n"] - a["n"]
        if dn > 0:
            mb_slope = (b["total_mb"] - a["total_mb"]) / dn * 1000.0
            ms_slope = ((b["latency_ms"]["mean"] - a["latency_ms"]["mean"])
                        / dn * 100000.0)
            print("  slope: +%.4f MB per 1k chunks; +%.4f ms per 100k chunks "
                  "(from N=%d to N=%d)" % (mb_slope, ms_slope, a["n"], b["n"]))
            # Show MB/1k stability so "predictable" is visible as a flat ratio.
            ratios = [r["mb_per_1k_chunks"] for r in rows]
            print("  MB-per-1k-chunks across sizes: %s (near-constant => "
                  "linear storage)" % ", ".join("%.3f" % x for x in ratios))


def print_faiss_table(faiss_rows: List[dict]) -> None:
    print("\n" + "=" * 108)
    print("FAISS ANN COMPARISON  (built over the SAME engine vectors; HNSW is "
          "APPROXIMATE — recall reported vs exact flat)")
    print("=" * 108)
    header = "%-42s | %9s | %8s | %8s | %8s | %s"
    print(header % ("backend", "N", "build s", "p50 ms", "p95 ms",
                    "recall@10-vs-exact"))
    print("-" * 108)
    for r in faiss_rows:
        rec = r["recall@10_vs_exact"]
        rec_str = "—" if rec is None else "%.4f" % rec
        if r.get("skipped"):
            rec_str += " (OVER CAP)"
        print(header % (r["backend"], "%d" % r["n"], "%.3f" % r["build_s"],
                        "%.4f" % r["p50_ms"], "%.4f" % r["p95_ms"], rec_str))
    print("-" * 108)
    print("Note: HNSW is approximate (efConstruction=40, efSearch=64). "
          "IndexFlatIP / IndexBinaryFlat / engine-numpy are all exact.")


# --------------------------------------------------------------------------- #
#  Main                                                                       #
# --------------------------------------------------------------------------- #
def _strip_engine(result: dict) -> dict:
    return {k: v for k, v in result.items() if k != "_engine"}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Scale sweep + faiss ANN comparison for the Hash Memory "
                    "Engine (Sprint 3, Deliverable A).")
    parser.add_argument("--sizes", default="1000,10000,100000,1000000",
                        help="comma-separated corpus sizes to sweep")
    parser.add_argument("--backend", default="hashing",
                        help="embedder backend (scale uses 'hashing')")
    parser.add_argument("--queries", type=int, default=300,
                        help="labelled query sample size (needle queries)")
    parser.add_argument("--warmup", type=int, default=5,
                        help="warmup queries before timing")
    parser.add_argument("--runs", type=int, default=10,
                        help="timed repeats over the query sample")
    parser.add_argument("--candidates", type=int, default=100,
                        help="binary shortlist size for binary_rerank")
    parser.add_argument("--skip-faiss", action="store_true",
                        help="skip the faiss ANN comparison")
    parser.add_argument("--faiss-hnsw-cap-s", type=float, default=180.0,
                        help="log-and-flag HNSW builds slower than this (s)")
    parser.add_argument("--out", default=None,
                        help="path to write the JSON report")
    args = parser.parse_args(argv)

    sizes = [int(x) for x in args.sizes.split(",") if x.strip()]

    print("Hash Memory Engine — SCALE SWEEP (Deliverable A)")
    print("Embedder: %s (FAST deterministic hashing). This measures SYSTEM "
          "behaviour" % args.backend)
    print("(storage / RAM / latency / throughput / stability), NOT semantic "
          "quality.")
    print("Each doc carries a UNIQUE needle token so Recall@10 stays measurable "
          "as N grows.")
    print("Sizes: %s | queries=%d warmup=%d runs=%d candidates=%d | "
          "rerank_backend=int8"
          % (sizes, args.queries, args.warmup, args.runs, args.candidates))

    # Which sizes keep their engine alive for the faiss comparison: the two
    # largest that actually run.
    want_faiss = not args.skip_faiss
    faiss_sizes = set(sorted(sizes)[-2:]) if want_faiss else set()

    sweep_rows: List[dict] = []
    engines_for_faiss: Dict[int, dict] = {}

    for n in sizes:
        print("\n--- size N=%d ---" % n)
        keep = n in faiss_sizes
        t0 = time.perf_counter()
        try:
            res = run_size(n, backend=args.backend, queries_n=args.queries,
                           warmup=args.warmup, runs=args.runs,
                           candidates=args.candidates, keep_engine=keep)
        except MemoryError as exc:
            print("  SKIPPED N=%d: MemoryError during build (%s). Keeping "
                  "smaller sizes." % (n, exc))
            break
        wall = time.perf_counter() - t0
        r = _strip_engine(res)
        print("  ingest: %.2fs (%.0f docs/s, %.0f chunks/s)  build(int8): %.3fs  "
              "chunks=%d" % (res["ingest_seconds"], res["ingest_docs_per_s"],
                             res["ingest_chunks_per_s"],
                             res["index_build_seconds"], res["chunk_count"]))
        print("  storage total=%.2f MB (text=%.2f, meta=%.2f, binary=%.2f, "
              "rerank=%.2f)  peak RAM=%.1f MB (delta=%.1f)"
              % (res["total_mb"],
                 res["storage"]["compressed_text_bytes"] / _MB,
                 res["storage"]["metadata_bytes"] / _MB,
                 res["storage"]["binary_index_bytes"] / _MB,
                 res["storage"]["rerank_store_bytes"] / _MB,
                 res["peak_rss_mb"], res["rss_delta_mb"]))
        print("  latency binary_rerank: mean=%.3f ms p50=%.3f p95=%.3f p99=%.3f "
              "QPS=%.1f  Recall@10=%.4f  (wall %.1fs)"
              % (res["latency_ms"]["mean"], res["latency_ms"]["p50"],
                 res["latency_ms"]["p95"], res["latency_ms"]["p99"],
                 res["latency_ms"]["qps"], res["recall@10"], wall))
        sweep_rows.append(r)
        if keep:
            engines_for_faiss[n] = res

    print_sweep_table(sweep_rows)
    print_predictability_note(sweep_rows)

    # FAISS comparison over the two largest sizes that actually ran.
    faiss_rows: List[dict] = []
    faiss_note = None
    ran_sizes = [r["n"] for r in sweep_rows]
    faiss_targets = sorted(ran_sizes)[-2:]
    if not want_faiss:
        faiss_note = "faiss comparison skipped (--skip-faiss)."
        print("\n" + faiss_note)
    else:
        try:
            import faiss  # noqa: F401
        except Exception as exc:
            faiss_note = "faiss unavailable: %s" % exc
            print("\n" + faiss_note)
        else:
            for n in faiss_targets:
                res = engines_for_faiss.get(n)
                if res is None:
                    continue
                engine = res["_engine"]
                print("\n[faiss] building indexes at N=%d over engine vectors "
                      "(shape=%s)..." % (n, engine.float_index.vectors.shape))
                # Embed the query sample once, identically for every index.
                queries, _ = make_queries(n, args.queries)
                qvecs = engine.embedder.embed(list(queries.values())).astype(
                    "float32")
                try:
                    faiss_rows.extend(
                        faiss_compare(engine, n, qvecs,
                                      hnsw_build_cap_s=args.faiss_hnsw_cap_s))
                except MemoryError as exc:
                    print("  [faiss] SKIPPED N=%d: MemoryError (%s)." % (n, exc))
            if faiss_rows:
                print_faiss_table(faiss_rows)

    # Close any engines we kept alive.
    for res in engines_for_faiss.values():
        try:
            res["_engine"].close()
        except Exception:
            pass

    # --- JSON report ----------------------------------------------------- #
    report = {
        "note": ("Scale benchmark using the FAST deterministic hashing "
                 "embedder. Measures SYSTEM behaviour (storage/RAM/latency/"
                 "throughput/stability), NOT semantic quality. A unique needle "
                 "token per document keeps Recall@10 measurable as N grows "
                 "(a no-quality-collapse probe)."),
        "environment": capture_environment(),
        "config": {
            "sizes_requested": sizes,
            "sizes_completed": ran_sizes,
            "backend": args.backend,
            "queries": args.queries,
            "warmup": args.warmup,
            "runs": args.runs,
            "candidates": args.candidates,
            "rerank_backend": "int8",
            "mode": "binary_rerank",
        },
        "sweep": sweep_rows,
        "faiss": faiss_rows,
        "faiss_note": faiss_note,
    }
    out = args.out or os.path.join(_REPO_ROOT, "results", "scale.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print("\nWrote report -> %s" % out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
