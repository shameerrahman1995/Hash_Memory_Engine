"""Deliverable A — multi-dataset generalisation for the Hash Memory Engine.

Runs ONE fixed config across several BEIR datasets and reports whether the
HME-INT8 two-stage pipeline (binary shortlist -> int8 rerank) retains at least
90% of the float baseline's Recall@10 on each dataset.  That >=90% retention is
the Sprint-2 "minimum requirement".

For every dataset:

  1. build one engine with the FIXED config (rerank_backend="float" so the
     full float vectors are kept in the float index),
  2. ``ingest_corpus(engine, corpus)`` ONCE,
  3. build an INT8 rerank store from ``engine.float_index.rows/.vectors``,
  4. baseline  = ``build_run(engine, queries, "float", 10)`` -> evaluate_run,
  5. HME-INT8  = set ``engine.retriever.rerank_store = int8_store``,
     ``first_stage_candidates = candidates`` and
     ``build_run(engine, queries, "binary_rerank", 10)`` -> evaluate_run,
  6. total storage per system from the REAL measured component bytes:
       baseline = raw_text + float index (n*dim*4) + metadata
       HME-INT8 = compressed_text + (binary codes + int8_store.nbytes()) + metadata

It prints a generalisation table and an OVERALL verdict, and writes
``results/generalization.json``.

Everything is measured on the real embeddings and real qrels — the int8 codes
are actually built and their byte sizes measured, not projected.

Usage:
  python scripts/generalization.py --datasets scifact,nfcorpus,arguana \
      --backend sentence-transformers
  python scripts/generalization.py --datasets tiny --backend hashing
  python -m scripts.generalization --datasets quora \
      --backend sentence-transformers --max-docs 40000 --max-queries 800
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(_REPO_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))

from hme import HashMemoryEngine, Config
from hme.eval.beir_loader import load_beir, download_beir
from hme.eval.runner import ingest_corpus, build_run
from hme.eval.metrics import evaluate_run
from hme.eval.environment import capture_environment
from hme.quantization import make_rerank_store


# ----------------------------------------------------------------- helpers
def _fmt_mb(n):
    return n / (1024.0 * 1024.0)


def _resolve_dataset(name, download):
    if name == "tiny":
        return os.path.join(_REPO_ROOT, "datasets", "tiny")
    known = os.path.join(_REPO_ROOT, "datasets", name)
    if os.path.exists(os.path.join(known, "corpus.jsonl")):
        return known
    if download:
        return download_beir(name, os.path.join(_REPO_ROOT, "datasets"))
    if os.path.exists(os.path.join(name, "corpus.jsonl")):
        return name
    raise SystemExit(
        "dataset %r not found under datasets/; pass --download or a path" % name
    )


def _truncate(corpus, queries, qrels, max_docs, max_queries):
    """Subsample a corpus/queries while KEEPING every qrels-referenced doc.

    Prints a WARNING whenever truncation actually happens.
    """
    if max_queries and len(queries) > max_queries:
        qids = list(queries)[:max_queries]
        queries = {q: queries[q] for q in qids}
        qrels = {q: qrels[q] for q in qids if q in qrels}
        print("  WARNING: truncated to %d queries" % len(queries))

    if max_docs and len(corpus) > max_docs:
        keep = set(list(corpus)[:max_docs])
        for rels in qrels.values():
            keep.update(rels.keys())        # never drop a judged doc
        corpus = {d: corpus[d] for d in corpus if d in keep}
        print("  WARNING: truncated corpus to %d docs (all qrels docs kept)"
              % len(corpus))

    return corpus, queries, qrels


# ------------------------------------------------------------- per-dataset
def run_dataset(name, args):
    data_folder = _resolve_dataset(name, args.download)
    corpus, queries, qrels = load_beir(data_folder, args.split)

    print("-" * 78)
    print("DATASET: %s" % name)
    corpus, queries, qrels = _truncate(
        corpus, queries, qrels, args.max_docs, args.max_queries)

    # FIXED config — do NOT tune per dataset.  rerank_backend="float" keeps the
    # full float vectors so we can both run the float baseline and build the
    # int8 rerank store from them.
    cfg = Config(
        store_dir=":memory:",
        embedding_backend=args.backend,
        binary_bits=args.binary_bits,
        first_stage_candidates=args.candidates,
        rerank_backend="float",
    )
    engine = HashMemoryEngine(cfg)

    print("  Embedder : %s  dim=%d  binary_bits=%d"
          % (engine.stats().get("embedder"), engine.dim, cfg.binary_bits))
    print("  Corpus   : %d docs   Queries: %d" % (len(corpus), len(queries)))

    t0 = time.perf_counter()
    ing = ingest_corpus(engine, corpus)
    ingest_seconds = time.perf_counter() - t0
    n_chunks = engine.stats()["chunk_count"]
    print("  Ingested : %d chunks (%d seen) in %.1fs"
          % (n_chunks, ing["chunks_seen"], ingest_seconds))

    dim = engine.dim

    # --- real measured component bytes -----------------------------------
    stats = engine.stats()
    raw_text = ing["original_text_bytes"]                # standard-RAG text
    comp_text = stats["compressed_text_bytes"]           # deduped + zstd
    meta_bytes = stats["metadata_bytes"]
    binary_bytes = engine.binary_index.size * engine.nbytes
    base_float_index = n_chunks * dim * 4                # float32 vectors kept

    # --- build the INT8 rerank store from the ingested float vectors ------
    rows = np.asarray(engine.float_index.rows, dtype=np.int64)
    vectors = np.asarray(engine.float_index.vectors, dtype=np.float32)
    int8_store = make_rerank_store("int8", dim)
    int8_store.build(rows, vectors)
    int8_bytes = int8_store.nbytes()

    # --- baseline: pure float retrieval ----------------------------------
    engine.retriever.rerank_store = None
    base_run, _ = build_run(engine, queries, "float", top_k=10)
    base_metrics = evaluate_run(qrels, base_run, (1, 5, 10))

    # --- HME-INT8: binary shortlist -> int8 rerank ------------------------
    engine.retriever.rerank_store = int8_store
    engine.config.first_stage_candidates = args.candidates
    int8_run, _ = build_run(engine, queries, "binary_rerank", top_k=10)
    int8_metrics = evaluate_run(qrels, int8_run, (1, 5, 10))

    # --- storage totals (real measured bytes) -----------------------------
    base_total = raw_text + base_float_index + meta_bytes
    int8_total = comp_text + (binary_bytes + int8_bytes) + meta_bytes

    b_r10 = base_metrics["Recall@10"]
    i_r10 = int8_metrics["Recall@10"]
    retention = (i_r10 / b_r10) if b_r10 > 0 else (1.0 if i_r10 == 0.0 else float("inf"))
    passed = bool(retention >= 0.90)
    reduction = (1.0 - int8_total / base_total) if base_total else 0.0

    engine.close()

    return {
        "dataset": name,
        "num_docs": len(corpus),
        "num_chunks": int(n_chunks),
        "num_queries": len(queries),
        "ingest_seconds": ingest_seconds,
        "baseline": {"metrics": base_metrics, "total_bytes": int(base_total),
                     "text_bytes": int(raw_text),
                     "index_bytes": int(base_float_index),
                     "metadata_bytes": int(meta_bytes)},
        "hme_int8": {"metrics": int8_metrics, "total_bytes": int(int8_total),
                     "text_bytes": int(comp_text),
                     "binary_bytes": int(binary_bytes),
                     "int8_bytes": int(int8_bytes),
                     "metadata_bytes": int(meta_bytes)},
        "recall10_retention": float(retention),
        "pass": passed,
        "storage_reduction": float(reduction),
    }


# ------------------------------------------------------------------ table
def _print_table(rows):
    print("\n" + "=" * 132)
    print("GENERALISATION TABLE  (fixed config across datasets; HME-INT8 must "
          "retain >=90% of baseline Recall@10)")
    print("=" * 132)
    header = ("%-10s | %-6s | %-7s | %-9s | %-10s | %-9s | %-6s | "
              "%-9s | %-10s | %-9s | %-10s | %-9s")
    print(header % ("dataset", "#docs", "#chunks", "base R@10", "INT8 R@10",
                    "retention", "PASS", "base NDCG", "INT8 NDCG",
                    "base MB", "INT8 MB", "reduction"))
    print("-" * 132)
    line = ("%-10s | %-6d | %-7d | %-9.4f | %-10.4f | %-8.1f%% | %-6s | "
            "%-9.4f | %-10.4f | %-9.2f | %-10.2f | %+8.1f%%")
    for r in rows:
        print(line % (
            r["dataset"], r["num_docs"], r["num_chunks"],
            r["baseline"]["metrics"]["Recall@10"],
            r["hme_int8"]["metrics"]["Recall@10"],
            100.0 * r["recall10_retention"],
            "PASS" if r["pass"] else "FAIL",
            r["baseline"]["metrics"]["NDCG@10"],
            r["hme_int8"]["metrics"]["NDCG@10"],
            _fmt_mb(r["baseline"]["total_bytes"]),
            _fmt_mb(r["hme_int8"]["total_bytes"]),
            100.0 * r["storage_reduction"],
        ))
    print("-" * 132)


# ------------------------------------------------------------------- main
def run(args):
    names = [d.strip() for d in args.datasets.split(",") if d.strip()]
    if not names:
        raise SystemExit("no datasets given")

    print("=" * 78)
    print("DELIVERABLE A — MULTI-DATASET GENERALISATION")
    print("=" * 78)
    print("  backend=%s  binary_bits=%d  first_stage_candidates=%d  "
          "rerank=int8" % (args.backend, args.binary_bits, args.candidates))
    print("  datasets: %s" % ", ".join(names))

    env = capture_environment(HashMemoryEngine(
        Config(store_dir=":memory:", embedding_backend=args.backend,
               binary_bits=args.binary_bits)))

    rows = []
    for name in names:
        rows.append(run_dataset(name, args))

    _print_table(rows)

    all_pass = all(r["pass"] for r in rows)
    print("\nOVERALL VERDICT: %s  (%d/%d datasets retain >=90%% of baseline "
          "Recall@10)"
          % ("PASS" if all_pass else "FAIL",
             sum(1 for r in rows if r["pass"]), len(rows)))

    report = {
        "backend": args.backend,
        "binary_bits": args.binary_bits,
        "first_stage_candidates": args.candidates,
        "rerank": "int8",
        "environment": env,
        "datasets": rows,
        "overall_pass": bool(all_pass),
        "num_pass": int(sum(1 for r in rows if r["pass"])),
        "num_datasets": len(rows),
    }
    os.makedirs(os.path.join(_REPO_ROOT, "results"), exist_ok=True)
    out = args.out or os.path.join(_REPO_ROOT, "results", "generalization.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print("\nWrote report -> %s" % out)
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description="Multi-dataset generalisation "
                                            "experiment (Deliverable A).")
    p.add_argument("--datasets", default="scifact,nfcorpus,arguana,quora",
                   help="comma-separated BEIR dataset names")
    p.add_argument("--backend", default="sentence-transformers",
                   choices=["hashing", "sentence-transformers"])
    p.add_argument("--split", default="test")
    p.add_argument("--download", action="store_true")
    p.add_argument("--candidates", type=int, default=100,
                   help="binary shortlist size for the int8 rerank stage")
    p.add_argument("--binary-bits", type=int, default=256)
    p.add_argument("--max-docs", type=int, default=None,
                   help="cap docs on LARGE datasets (qrels docs always kept)")
    p.add_argument("--max-queries", type=int, default=None)
    p.add_argument("--out", default=None)
    return run(p.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
