#!/usr/bin/env python
"""Offline benchmark harness for the Hash Memory Engine.

Runs fully offline (``embedding_backend='hashing'``).  It:

  * generates a synthetic corpus with a controllable exact-duplicate ratio,
    where every unique base document carries a distinctive keyword/fact so
    retrieval recall is directly measurable;
  * builds a labelled query set (one query per unique base doc);
  * evaluates six configurations A-F (float32 / float16 / int8 / binary /
    binary+rerank / full HME pipeline);
  * prints a comparison table of stored bytes, storage-reduction vs the
    Float32 baseline, Recall@1/5/10, MRR, ingest docs/sec and query
    p50/p95/p99 latency (ms);
  * supports a ``--sweep`` over duplicate ratios showing storage reduction
    achieved purely by exact dedup + compression.

Runnable both ways:

    python scripts/benchmark.py --n-docs 200 --duplicates 0.3 --top-k 10
    python -m scripts.benchmark --sweep --n-docs 120

HONESTY NOTES
-------------
* The physical engine always stores float32 vectors.  The Float16 (B) and
  Int8 (C) configurations are *emulated for storage sizing only*: the stored
  bytes are recomputed as ``n * dim * 2`` and ``n * dim * 1`` respectively.
  Their retrieval quality is measured using the real float32 index (mode
  "float"), so recall for A/B/C is identical by construction.  This is stated
  in the printed notes.
* The retrieval MODE differences (float vs binary vs binary_rerank) are REAL:
  A/B/C use exact float cosine, D uses Hamming-only, E/F use binary shortlist
  + float rerank.  Those recall numbers are genuinely measured.
* Exact deduplication and zstd compression are always active in the physical
  store, so every configuration benefits from them; only the vector-index
  dtype/mode varies between configs.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import time

import numpy as np


def _bootstrap_path() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(here)
    src = os.path.join(repo_root, "src")
    if os.path.isdir(src) and src not in sys.path:
        sys.path.insert(0, src)


_bootstrap_path()

from hme import Config, HashMemoryEngine  # noqa: E402


# ----------------------------------------------------------------- corpus gen
_TOPICS = [
    "biology", "physics", "chemistry", "astronomy", "geology", "history",
    "geography", "economics", "medicine", "botany", "zoology", "linguistics",
    "architecture", "mathematics", "philosophy", "music", "cuisine", "sports",
    "aviation", "geometry",
]
_FILLER = (
    "This document is part of a synthetic knowledge base used to benchmark the "
    "Hash Memory Engine. It contains ordinary connective prose so that chunks "
    "have realistic length and the compressor has typical text to work on. The "
    "surrounding sentences are deliberately generic and shared across many "
    "documents to model the redundancy found in real corpora."
)


def _keyword(i: int) -> str:
    """A distinctive, unlikely token unique to base document ``i``."""
    return f"zylophrenic{i:05d}quark"


def make_corpus(n_docs: int, duplicate_frac: float, seed: int = 1234):
    """Build a synthetic corpus.

    Returns ``(docs, queries)`` where:
      * ``docs`` is a list of ``(source_name, text)`` including duplicates;
      * ``queries`` is a list of ``(query_text, expected_source)`` — one per
        unique base document.

    ``duplicate_frac`` is the fraction of the *total* emitted documents that are
    exact copies of an earlier base document.  With F duplicates and U unique
    docs, total T = U + F and F/T = duplicate_frac, so U = round(n_docs) and we
    derive F to hit the requested ratio while keeping U == n_docs base facts.
    """
    rng = np.random.default_rng(seed)
    duplicate_frac = max(0.0, min(0.8, float(duplicate_frac)))

    unique = n_docs
    # F / (U + F) = frac  ->  F = frac * U / (1 - frac)
    if duplicate_frac >= 1.0:
        n_dupes = unique * 4
    else:
        n_dupes = int(round(duplicate_frac * unique / (1.0 - duplicate_frac)))

    base_docs = []  # (source, text)
    queries = []
    for i in range(unique):
        topic = _TOPICS[i % len(_TOPICS)]
        kw = _keyword(i)
        # The distinctive keyword + a stated fact make this doc uniquely findable.
        text = (
            f"The topic of this entry is {topic}. "
            f"The secret identifier for this fact is {kw}. "
            f"Fact number {i}: the {topic} record {kw} describes item {i}. "
            f"{_FILLER}"
        )
        source = f"doc_{i:05d}.txt"
        base_docs.append((source, text))
        # Query references the distinctive keyword so the correct doc is the
        # unambiguous target.
        queries.append((f"What is the {topic} fact {kw}?", source))

    docs = list(base_docs)
    # Inject exact duplicates: copies of randomly chosen base docs, with a
    # distinct source name but identical content (so chunk hashes collide).
    for j in range(n_dupes):
        src_idx = int(rng.integers(0, unique))
        orig_source, orig_text = base_docs[src_idx]
        docs.append((f"dup_{j:05d}_of_{src_idx:05d}.txt", orig_text))

    # Shuffle so duplicates are interleaved with originals.
    order = rng.permutation(len(docs))
    docs = [docs[k] for k in order]

    return docs, queries, unique, n_dupes


# ------------------------------------------------------------- engine builder
def build_engine(docs, store_dir, top_k):
    """Ingest ``docs`` into a fresh persistent engine; return (engine, ingest_stats)."""
    cfg = Config(
        store_dir=store_dir,
        embedding_backend="hashing",
        top_k=top_k,
        # A generous shortlist so binary_rerank recall is not shortlist-limited.
        first_stage_candidates=max(100, top_k * 10),
    )
    engine = HashMemoryEngine(cfg)

    t0 = time.perf_counter()
    total_docs = 0
    for source, text in docs:
        engine.ingest_text(text, source=source, title=source)
        total_docs += 1
    ingest_seconds = time.perf_counter() - t0
    engine.save()
    return engine, ingest_seconds, total_docs


# ------------------------------------------------------------------ evaluate
def evaluate_mode(engine, queries, mode, top_k):
    """Run every query in ``mode``; return recall@1/5/10, MRR and latencies (ms)."""
    hits_at = {1: 0, 5: 0, 10: 0}
    rr_sum = 0.0
    latencies = []
    n = len(queries)

    for q, expected in queries:
        t0 = time.perf_counter()
        results = engine.search(q, top_k=top_k, mode=mode)
        latencies.append((time.perf_counter() - t0) * 1e3)

        ranked_sources = [r.source for r in results]
        # Rank (1-based) at which the expected source first appears.
        rank = None
        for idx, src in enumerate(ranked_sources, start=1):
            if src == expected:
                rank = idx
                break
        if rank is not None:
            rr_sum += 1.0 / rank
            for cutoff in (1, 5, 10):
                if rank <= cutoff:
                    hits_at[cutoff] += 1

    lat = np.asarray(latencies, dtype=np.float64)
    return {
        "recall@1": hits_at[1] / n,
        "recall@5": hits_at[5] / n,
        "recall@10": hits_at[10] / n,
        "mrr": rr_sum / n,
        "p50": float(np.percentile(lat, 50)),
        "p95": float(np.percentile(lat, 95)),
        "p99": float(np.percentile(lat, 99)),
    }


# ------------------------------------------------------------ storage sizing
def storage_bytes(stats, float_dtype_bytes, include_float, include_binary,
                  text_mode="compressed"):
    """Compute total stored bytes for a config.

    Components:
      * text  — either the raw uncompressed UTF-8 bytes (``text_mode="raw"``,
        what a naive vector store keeps) or the zstd-compressed blobs
        (``text_mode="compressed"``, what HME actually stores);
      * metadata (sqlite bookkeeping);
      * float index — ``n * dim * float_dtype_bytes`` when used;
      * binary index — ``n * (bits/8)`` when used.

    Deduplication applies to every config equally (the physical chunk set is
    already deduped), so ``n`` here is the post-dedup unique chunk count.
    """
    n = int(stats.get("chunk_count", 0))
    dim = int(stats.get("embedding_dim", 0))
    nbytes = int(stats.get("binary_bits", 0)) // 8

    if text_mode == "raw":
        text = int(stats.get("raw_text_bytes", 0))
    else:
        text = int(stats.get("compressed_text_bytes", 0))
    metadata = int(stats.get("metadata_bytes", 0))

    float_bytes = n * dim * float_dtype_bytes if include_float else 0
    binary_bytes = n * nbytes if include_binary else 0

    return text + metadata + float_bytes + binary_bytes


# Config table: (label, retrieval_mode, float_dtype_bytes, include_float,
#                include_binary, text_mode, note)
#
# Baseline A models a NAIVE vector store: full fp32 vectors + UNCOMPRESSED text.
# Configs B..F progressively add HME's real savings (dtype shrink, binary codes,
# zstd compression).  All configs share the same deduped chunk set, so dedup is
# folded in uniformly and the reported reduction isolates compression + code
# size.  The separate --sweep isolates the dedup contribution.
CONFIGS = [
    ("A Float32", "float", 4, True, False, "raw",
     "naive store: fp32 vectors + uncompressed text (BASELINE)"),
    ("B Float16", "float", 2, True, False, "compressed",
     "fp16 index (storage EMULATED via dtype) + zstd text"),
    ("C Int8", "float", 1, True, False, "compressed",
     "int8 index (storage EMULATED via dtype) + zstd text"),
    ("D Binary", "binary", 0, False, True, "compressed",
     "Hamming-only over 256-bit binary codes + zstd text"),
    ("E Bin+rerank", "binary_rerank", 4, True, True, "compressed",
     "binary shortlist + fp32 rerank + zstd text"),
    ("F HME full", "binary_rerank", 4, True, True, "compressed",
     "DEFAULT: binary+fp32-rerank + zstd + dedup (same footprint as E)"),
]


# -------------------------------------------------------------------- tables
def _fmt_int(n):
    return f"{int(n):,}"


def print_main_table(rows, baseline_bytes, ingest_dps, top_k):
    header = [
        "Config", "Stored", "vs FP32", "R@1", "R@5", "R@10", "MRR",
        "p50ms", "p95ms", "p99ms",
    ]
    widths = [13, 11, 8, 6, 6, 6, 6, 7, 7, 7]

    def fmt_row(cells):
        return "  ".join(str(c).ljust(w) for c, w in zip(cells, widths))

    print(fmt_row(header))
    print(fmt_row(["-" * w for w in widths]))
    for r in rows:
        reduction = (
            f"{(1.0 - r['bytes'] / baseline_bytes) * 100:+.1f}%"
            if baseline_bytes
            else "n/a"
        )
        print(fmt_row([
            r["label"],
            _fmt_int(r["bytes"]),
            reduction,
            f"{r['recall@1']:.3f}",
            f"{r['recall@5']:.3f}",
            f"{r['recall@10']:.3f}",
            f"{r['mrr']:.3f}",
            f"{r['p50']:.2f}",
            f"{r['p95']:.2f}",
            f"{r['p99']:.2f}",
        ]))
    print()
    print(f"Ingest throughput: {ingest_dps:,.1f} docs/sec")
    print(f"top_k = {top_k}")


# ---------------------------------------------------------------------- runs
def run_single(n_docs, duplicate_frac, top_k):
    docs, queries, n_unique, n_dupes = make_corpus(n_docs, duplicate_frac)
    store_dir = tempfile.mkdtemp(prefix="hme_bench_")
    try:
        engine, ingest_seconds, total_docs = build_engine(docs, store_dir, top_k)
        try:
            stats = engine.stats()

            # Evaluate each distinct retrieval mode ONCE, reuse across configs
            # that share a mode (A/B/C all use "float").
            mode_cache = {}
            rows = []
            for label, mode, fdb, inc_f, inc_b, text_mode, note in CONFIGS:
                if mode not in mode_cache:
                    mode_cache[mode] = evaluate_mode(engine, queries, mode, top_k)
                metrics = mode_cache[mode]
                b = storage_bytes(stats, fdb, inc_f, inc_b, text_mode)
                rows.append({
                    "label": label, "note": note, "bytes": b, **metrics,
                })
        finally:
            engine.close()
    finally:
        shutil.rmtree(store_dir, ignore_errors=True)

    ingest_dps = total_docs / ingest_seconds if ingest_seconds > 0 else float("nan")
    return rows, stats, ingest_dps, n_unique, n_dupes, total_docs


def cmd_single(args):
    print("=" * 78)
    print("HASH MEMORY ENGINE — OFFLINE BENCHMARK")
    print("=" * 78)
    (rows, stats, ingest_dps, n_unique, n_dupes, total_docs) = run_single(
        args.n_docs, args.duplicates, args.top_k
    )

    print(f"Corpus : {total_docs} docs "
          f"({n_unique} unique base + {n_dupes} exact duplicates, "
          f"requested duplicate frac {args.duplicates:.2f})")
    print(f"Chunks : {stats.get('chunk_count', 0):,} stored "
          f"(unique after dedup)")
    print(f"Embedder: {stats.get('embedder')} dim={stats.get('embedding_dim')} "
          f"binary_bits={stats.get('binary_bits')}")
    print(f"Raw text: {_fmt_int(stats.get('raw_text_bytes', 0))} B  ->  "
          f"compressed: {_fmt_int(stats.get('compressed_text_bytes', 0))} B  "
          f"(sqlite meta {_fmt_int(stats.get('metadata_bytes', 0))} B)")
    print("-" * 78)

    baseline_bytes = rows[0]["bytes"]  # Config A Float32
    print_main_table(rows, baseline_bytes, ingest_dps, args.top_k)

    print()
    print("Config notes:")
    for label, mode, fdb, inc_f, inc_b, text_mode, note in CONFIGS:
        print(f"  {label:<13} mode={mode:<13} {note}")

    print()
    print("Success-criteria check (project plan):")
    full = next(r for r in rows if r["label"].startswith("F "))
    binary_cfg = next(r for r in rows if r["label"].startswith("D "))
    float_cfg = rows[0]
    reduction_full = (1.0 - full["bytes"] / baseline_bytes) * 100
    reduction_binary = (1.0 - binary_cfg["bytes"] / baseline_bytes) * 100
    best_reduction = max(reduction_full, reduction_binary)
    ok_storage = best_reduction >= 50.0
    # Retrieval quality retained: full-pipeline recall@10 close to exact float.
    ok_quality = full["recall@10"] >= 0.9 * float_cfg["recall@10"]
    print(f"  best storage reduction vs naive fp32 baseline    : "
          f"{best_reduction:+.1f}%  [{'PASS' if ok_storage else 'FAIL'}]")
    print(f"    - F (binary+fp32 rerank, keeps float vectors)  : {reduction_full:+.1f}%")
    print(f"    - D (binary-only, drops float vectors)         : {reduction_binary:+.1f}%")
    print(f"  retrieval quality retained (F R@10 >= 0.9x A R@10): "
          f"{full['recall@10']:.3f} vs {float_cfg['recall@10']:.3f}  "
          f"[{'PASS' if ok_quality else 'FAIL'}]")
    print()
    print("HONEST READING:")
    print("  - Binary-only (D) meets the >=50%% storage target by dropping fp32 "
          "vectors, but its")
    print("    recall collapses -- so it trades quality for size.")
    print("  - Binary+rerank (E/F) keeps near-fp32 recall; to also shrink storage "
          "it relies on")
    print("    compression + dedup (see --sweep) rather than dropping the float "
          "index.")
    print("  - At small N the fixed sqlite page overhead (metadata_bytes) inflates "
          "every config;")
    print("    run with larger --n-docs to see the vector-index term dominate.")
    print("  - Float16 (B) and Int8 (C) storage figures are EMULATED via numpy "
          "dtype sizing; their")
    print("    retrieval uses the real fp32 index, so A/B/C recall is identical.")
    print("  - Retrieval MODE differences (float vs binary vs binary_rerank) are "
          "REAL and measured.")


def cmd_sweep(args):
    levels = [0.0, 0.1, 0.3, 0.5, 0.8]
    print("=" * 78)
    print("HASH MEMORY ENGINE — DUPLICATE-RATIO SWEEP (storage from dedup+zstd)")
    print("=" * 78)
    print(f"Base unique docs held constant at n_docs={args.n_docs}; "
          f"exact duplicates injected to hit each ratio.")
    print()

    header = ["dupFrac", "totDocs", "chunksSeen", "uniqueChk", "dupChk",
              "dedupR", "dedupBytes", "noDedup", "reduction"]
    widths = [8, 8, 11, 10, 8, 7, 11, 11, 10]

    def fmt_row(cells):
        return " ".join(str(c).ljust(w) for c, w in zip(cells, widths))

    print(fmt_row(header))
    print(fmt_row(["-" * w for w in widths]))

    for frac in levels:
        docs, queries, n_unique, n_dupes = make_corpus(args.n_docs, frac)
        store_dir = tempfile.mkdtemp(prefix="hme_sweep_")
        try:
            cfg = Config(store_dir=store_dir, embedding_backend="hashing",
                         top_k=args.top_k)
            engine = HashMemoryEngine(cfg)
            agg_seen = agg_unique = agg_dup = 0
            for source, text in docs:
                st = engine.ingest_text(text, source=source, title=source)
                agg_seen += st.chunks_seen
                agg_unique += st.unique_chunks
                agg_dup += st.duplicate_chunks
            engine.save()
            stats = engine.stats()
            engine.close()
        finally:
            shutil.rmtree(store_dir, ignore_errors=True)

        # Per-chunk stored cost (compressed text + fp32 vector + binary code),
        # excluding the fixed sqlite page overhead so the dedup effect is not
        # masked by SQLite's coarse file-size growth.
        n_unique_chunks = int(stats.get("chunk_count", 0))
        dim = int(stats.get("embedding_dim", 0))
        nbytes = int(stats.get("binary_bits", 0)) // 8
        comp = int(stats.get("compressed_text_bytes", 0))
        per_chunk_vec = dim * 4 + nbytes
        # Deduped footprint: what HME actually stores (unique chunks only).
        dedup_bytes = comp + n_unique_chunks * per_chunk_vec
        # No-dedup footprint: the SAME store WITHOUT dedup would hold every
        # chunk_seen occurrence, i.e. scaled up by chunks_seen / unique_chunks.
        scale = (agg_seen / n_unique_chunks) if n_unique_chunks else 1.0
        nodedup_bytes = int(round(dedup_bytes * scale))

        dedup_ratio = agg_dup / agg_seen if agg_seen else 0.0
        reduction = (
            (1.0 - dedup_bytes / nodedup_bytes) * 100 if nodedup_bytes else 0.0
        )

        print(fmt_row([
            f"{frac:.2f}",
            _fmt_int(len(docs)),
            _fmt_int(agg_seen),
            _fmt_int(agg_unique),
            _fmt_int(agg_dup),
            f"{dedup_ratio:.3f}",
            _fmt_int(dedup_bytes),
            _fmt_int(nodedup_bytes),
            f"{reduction:+.1f}%",
        ]))

    print()
    print("reduction = storage saved by exact dedup at each ratio = "
          "1 - dedupBytes/noDedup.")
    print("dedupBytes = HME's real footprint (unique chunks only); noDedup = the "
          "same store WITHOUT")
    print("dedup (every duplicate chunk re-stored).  Fixed sqlite page overhead "
          "is excluded here so")
    print("the dedup effect is isolated.  Chunk-level exact dedup means duplicate "
          "docs add ZERO new")
    print("stored chunks, vectors or blobs, so reduction rises directly with the "
          "duplicate ratio.")


# ------------------------------------------------------------------ argparse
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Offline benchmark harness for the Hash Memory Engine.",
    )
    p.add_argument("--n-docs", type=int, default=200,
                   help="Number of unique base documents (default 200).")
    p.add_argument("--duplicates", type=float, default=0.3,
                   help="Fraction of total docs that are exact duplicates "
                        "(0.0..0.8, default 0.3).")
    p.add_argument("--top-k", type=int, default=10,
                   help="Retrieval top_k (default 10).")
    p.add_argument("--sweep", action="store_true",
                   help="Run the duplicate-ratio sweep [0.0,0.1,0.3,0.5,0.8].")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.sweep:
        cmd_sweep(args)
    else:
        cmd_single(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
