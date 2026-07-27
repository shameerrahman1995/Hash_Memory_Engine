"""Sprint 1 decisive experiment: compact reranking vectors.

Answers the go/no-go question from the roadmap:

    Can we keep the two-stage quality benefit WITHOUT storing full float32
    rerank vectors?

It ingests a BEIR dataset ONCE, then evaluates the identical binary->rerank
pipeline with four rerank backends (float32 / float16 / int8 / pq), plus the
float baseline and binary-only reference.  It prints:

  1. the go/no-go table (Recall@10, NDCG@10, latency, total storage vs baseline);
  2. a detailed per-component storage breakdown;
  3. a candidate-pool sweep (20/50/100/200/500).

Everything is measured on the real embeddings and real qrels — the quantised
codes are actually built and their byte sizes measured, not projected.

Usage:
  python scripts/quantization_experiment.py --dataset scifact \
      --backend sentence-transformers --top-k 10
  python scripts/quantization_experiment.py --dataset scifact --backend hashing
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
from hme.eval.metrics import evaluate_run, recall_at_k
from hme.eval.environment import capture_environment
from hme.quantization import make_rerank_store


# ----------------------------------------------------------------- helpers
def _fmt_bytes(n):
    n = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return ("%.0f %s" % (n, unit)) if unit == "B" else ("%.1f %s" % (n, unit))
        n /= 1024


def _pct(x):
    return "%+.1f%%" % (100.0 * x)


def _latency_stats(latencies):
    a = np.asarray(latencies, dtype=np.float64) * 1000.0  # ms
    return {
        "mean": float(a.mean()),
        "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
        "qps": float(1000.0 / a.mean()) if a.mean() > 0 else 0.0,
    }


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


# ------------------------------------------------------------- experiment
def run(args):
    data_folder = _resolve_dataset(args.dataset, args.download)
    corpus, queries, qrels = load_beir(data_folder, "test")

    if args.max_docs and len(corpus) > args.max_docs:
        keep = set(list(corpus)[: args.max_docs])
        for rels in qrels.values():
            keep.update(rels.keys())            # never drop a judged doc
        corpus = {d: corpus[d] for d in corpus if d in keep}
        print("WARNING: truncated corpus to %d docs" % len(corpus))
    if args.max_queries and len(queries) > args.max_queries:
        qids = list(queries)[: args.max_queries]
        queries = {q: queries[q] for q in qids}
        qrels = {q: qrels[q] for q in qids if q in qrels}
        print("WARNING: truncated to %d queries" % len(queries))

    cfg = Config(
        store_dir=":memory:",
        embedding_backend=args.backend,
        rerank_backend="float",           # keep float vectors so we can build all stores
        first_stage_candidates=args.candidates,
        binary_bits=args.binary_bits,
    )
    engine = HashMemoryEngine(cfg)

    env = capture_environment(engine)
    print("=" * 78)
    print("QUANTISED RERANKING EXPERIMENT — %s" % args.dataset)
    print("=" * 78)
    print("  Embedder : %s  dim=%d  binary_bits=%d"
          % (engine.stats().get("embedder"), engine.dim, cfg.binary_bits))
    print("  Corpus   : %d docs   Queries: %d" % (len(corpus), len(queries)))

    t0 = time.perf_counter()
    ing = ingest_corpus(engine, corpus)
    ingest_seconds = time.perf_counter() - t0
    n = engine.stats()["chunk_count"]
    print("  Ingested : %d chunks (%d seen) in %.1fs"
          % (n, ing["chunks_seen"], ingest_seconds))

    dim = engine.dim
    rows = np.asarray(engine.float_index.rows, dtype=np.int64)
    vectors = np.asarray(engine.float_index.vectors, dtype=np.float32)

    # component storage constants (bytes) shared across systems
    comp_text = engine.stats()["compressed_text_bytes"]          # deduped + zstd
    raw_text = ing["original_text_bytes"]                        # standard-RAG text
    meta_bytes = engine.stats()["metadata_bytes"]
    binary_bytes = engine.binary_index.size * engine.nbytes
    n_seen = ing["chunks_seen"]

    # build the rerank stores once
    stores = {}
    for kind in ("float32", "float16", "int8", "pq"):
        kwargs = {"m": args.pq_m} if kind == "pq" else {}
        s = make_rerank_store(kind, dim, **kwargs)
        s.build(rows, vectors)
        stores[kind] = s

    # ---- evaluate each system ------------------------------------------
    def eval_run(mode, store=None, candidates=None):
        engine.retriever.rerank_store = store
        if candidates is not None:
            engine.config.first_stage_candidates = candidates
        run_dict, lat = build_run(engine, queries, mode, top_k=args.top_k)
        metrics = evaluate_run(qrels, run_dict, (1, 5, 10))
        return metrics, _latency_stats(lat), run_dict

    systems = []  # (key, label, metrics, latency, storage dict)

    def storage_for(text_b, float_b, fp16_b, int8_b, pq_b, binary_b):
        semantic = float_b + fp16_b + int8_b + pq_b + binary_b
        total = text_b + semantic + meta_bytes
        return {
            "text": text_b, "metadata": meta_bytes, "float": float_b,
            "fp16": fp16_b, "int8": int8_b, "pq": pq_b, "binary": binary_b,
            "semantic_index": semantic, "total": total,
        }

    # A: Float32 standard-RAG baseline (no dedup, no compression, float index)
    m, l, _ = eval_run("float")
    base_float_index = n_seen * dim * 4
    systems.append(("A_baseline", "Float32 baseline", m, l,
                    storage_for(raw_text, base_float_index, 0, 0, 0, 0)))

    # Binary only
    m, l, _ = eval_run("binary")
    systems.append(("binary_only", "Binary only", m, l,
                    storage_for(comp_text, 0, 0, 0, 0, binary_bytes)))

    # HME-FP32 / FP16 / INT8 / PQ (binary shortlist + quantised rerank)
    for kind, label in (("float32", "HME-FP32"), ("float16", "HME-FP16"),
                        ("int8", "HME-INT8"), ("pq", "HME-PQ")):
        m, l, _ = eval_run("binary_rerank", store=stores[kind],
                           candidates=args.candidates)
        fb = stores[kind].nbytes() if kind == "float32" else 0
        f16 = stores[kind].nbytes() if kind == "float16" else 0
        i8 = stores[kind].nbytes() if kind == "int8" else 0
        pq = stores[kind].nbytes() if kind == "pq" else 0
        systems.append((kind, label, m, l,
                        storage_for(comp_text, fb, f16, i8, pq, binary_bytes)))

    _print_gono(systems)
    _print_breakdown(systems)

    # ---- candidate-pool sweep (using INT8 store — the target config) ----
    sweep = _candidate_sweep(engine, queries, qrels, stores["int8"], args)

    report = {
        "dataset": args.dataset, "backend": args.backend, "dim": dim,
        "n_chunks": int(n), "n_seen": int(n_seen), "ingest_seconds": ingest_seconds,
        "environment": env,
        "systems": [
            {"key": k, "label": lb, "metrics": m, "latency": l, "storage": st}
            for (k, lb, m, l, st) in systems
        ],
        "candidate_sweep": sweep,
    }
    os.makedirs(os.path.join(_REPO_ROOT, "results"), exist_ok=True)
    out = args.out or os.path.join(_REPO_ROOT, "results",
                                   "quantization_%s.json" % args.dataset)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print("\nWrote report -> %s" % out)
    return 0


def _candidate_sweep(engine, queries, qrels, int8_store, args):
    print("\n" + "=" * 78)
    print("CANDIDATE-POOL SWEEP  (INT8 rerank; smallest pool that keeps quality)")
    print("=" * 78)
    print("%-11s | %-15s | %-11s | %-8s | %-9s"
          % ("candidates", "pool cover@C", "final R@10", "NDCG@10", "mean ms"))
    print("-" * 68)
    rows = []
    for c in [int(x) for x in args.candidate_sweep.split(",")]:
        # pool coverage: does the C-chunk binary shortlist contain the gold doc
        # (recall@C of the binary stage) — this is the ceiling reranking can reach.
        engine.retriever.rerank_store = None
        engine.config.first_stage_candidates = c
        pool_run, _ = build_run(engine, queries, "binary", top_k=c)
        cover = recall_at_k(qrels, pool_run, c)
        # final: binary shortlist c -> int8 rerank
        engine.retriever.rerank_store = int8_store
        engine.config.first_stage_candidates = c
        fin_run, lat = build_run(engine, queries, "binary_rerank", top_k=args.top_k)
        fm = evaluate_run(qrels, fin_run, (1, 5, 10))
        ls = _latency_stats(lat)
        print("%-11d | %-15.4f | %-11.4f | %-8.4f | %-9.2f"
              % (c, cover, fm["Recall@10"], fm["NDCG@10"], ls["mean"]))
        rows.append({"candidates": c, "pool_coverage_recall@C": cover,
                     "final_recall@10": fm["Recall@10"],
                     "ndcg@10": fm["NDCG@10"], "mean_ms": ls["mean"]})
    return rows


def _print_gono(systems):
    base = systems[0]
    b_r10 = base[2]["Recall@10"]; b_ndcg = base[2]["NDCG@10"]
    b_lat = base[3]["mean"]; b_total = base[4]["total"]
    print("\n" + "=" * 100)
    print("GO / NO-GO TABLE  (targets: R@10 & NDCG@10 >= 95% of baseline; faster; total storage >= 40% smaller)")
    print("=" * 100)
    print("%-16s | %-8s | %-8s | %-8s | %-9s | %-10s | %-9s | %s"
          % ("System", "R@10", "NDCG@10", "mean ms", "storage", "vs base", "%base R@10", "milestone"))
    print("-" * 100)
    for key, label, m, l, st in systems:
        r10 = m["Recall@10"]; ndcg = m["NDCG@10"]; lat = l["mean"]; total = st["total"]
        red = 1.0 - total / b_total if b_total else 0.0
        qr = r10 / b_r10 if b_r10 else 0.0
        nr = ndcg / b_ndcg if b_ndcg else 0.0
        milestone = ""
        if key not in ("A_baseline", "binary_only"):
            ok = (qr >= 0.95) and (nr >= 0.95) and (lat < b_lat) and (red >= 0.40)
            milestone = "PASS ✓" if ok else "no"
        print("%-16s | %-8.4f | %-8.4f | %-8.2f | %-9s | %-10s | %-9.3f | %s"
              % (label, r10, ndcg, lat, _fmt_bytes(total), _pct(red), qr, milestone))
    print("-" * 100)


def _print_breakdown(systems):
    print("\n" + "=" * 100)
    print("STORAGE BREAKDOWN  (real measured component bytes)")
    print("=" * 100)
    comp_rows = [("Text blobs", "text"), ("Metadata database", "metadata"),
                 ("Float vectors", "float"), ("FP16 vectors", "fp16"),
                 ("INT8 vectors", "int8"), ("PQ codes+book", "pq"),
                 ("Binary codes", "binary"),
                 ("Semantic index", "semantic_index"), ("TOTAL", "total")]
    header = "%-19s" % "Component"
    for _, label, _, _, _ in systems:
        header += " | %-11s" % label
    print(header)
    print("-" * len(header))
    for row_label, key in comp_rows:
        line = "%-19s" % row_label
        for _, _, _, _, st in systems:
            v = st.get(key, 0)
            line += " | %-11s" % (_fmt_bytes(v) if v else "—")
        print(line)


def main(argv=None):
    p = argparse.ArgumentParser(description="Quantised reranking experiment.")
    p.add_argument("--dataset", default="scifact")
    p.add_argument("--download", action="store_true")
    p.add_argument("--backend", default="sentence-transformers",
                   choices=["hashing", "sentence-transformers"])
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--candidates", type=int, default=100,
                   help="binary shortlist size for the main table")
    p.add_argument("--candidate-sweep", default="20,50,100,200,500")
    p.add_argument("--binary-bits", type=int, default=256)
    p.add_argument("--pq-m", type=int, default=48)
    p.add_argument("--max-docs", type=int, default=None)
    p.add_argument("--max-queries", type=int, default=None)
    p.add_argument("--out", default=None)
    return run(p.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
