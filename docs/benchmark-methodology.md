# Benchmark methodology

This document defines how the Hash Memory Engine is evaluated. It states the
hypothesis, the baseline configurations, the datasets, the metrics, and the
success criteria. The measurements are produced by
[`scripts/benchmark.py`](../scripts/benchmark.py), which runs **fully offline**
using the deterministic `HashingEmbedder` so results are reproducible with no
model download or network access.

---

## Hypothesis

> A **content-addressed, compressed store** combined with **compact semantic
> retrieval** (binary codes with float reranking) reduces RAG memory storage by
> **≥ 50%** versus a full-precision float baseline, while retaining
> **≥ 90–95%** of the baseline's retrieval quality.

Two independent levers drive the storage reduction:

1. **Exact dedup + compression of text.** BLAKE3 content addressing removes
   duplicate chunks entirely; Zstandard shrinks what remains.
2. **Compact vector representations.** Sign-based binary codes are ~32× smaller
   than float32 per vector and carry the first retrieval stage; a small float
   rerank recovers accuracy.

The retention target is measured against a float32 RAG baseline on the same
corpus and queries.

---

## Baseline configurations (A–F)

`scripts/benchmark.py` runs the same corpus and query set through six retrieval
configurations so storage and quality can be compared on equal footing:

| Config | Vector representation | Retrieval path | Purpose |
| --- | --- | --- | --- |
| **A** | float32 | exact cosine (`mode="float"`) | The quality/quality-ceiling baseline. |
| **B** | float16 | exact cosine | Half-precision storage vs. quality trade-off. |
| **C** | int8 (scalar quantised) | exact cosine | Aggressive quantisation storage vs. quality. |
| **D** | binary codes | Hamming only (`mode="binary"`) | Smallest, fastest, lowest-fidelity stage alone. |
| **E** | binary → float rerank | `mode="binary_rerank"` | The engine default: compact shortlist + exact rerank. |
| **F** | full system | dedup + zstd + binary_rerank | End-to-end proposed system as shipped. |

> Configs B and C exercise the quantised representations described in Phase 4 of
> the [roadmap](roadmap.md); where a quantised index is not yet available they
> are reported as planned rather than measured. Configs A, D, E, and F use only
> representations present in the MVP.

For each config the harness records the on-disk/in-memory storage footprint
(compressed text bytes + metadata bytes + float index bytes + binary index
bytes, as returned by `HashMemoryEngine.stats()`), retrieval quality, and
latency.

---

## Datasets

### Corpus sizes

Synthetic corpora are generated at three scales so behaviour can be observed as
the store grows:

| Scale | Chunks |
| --- | --- |
| Small | 10,000 |
| Medium | 100,000 |
| Large | 1,000,000 |

The numpy brute-force indexes are adequate through the large (1M) scale for the
MVP; larger scales are future work (see roadmap Phase 4/5).

### Duplicate-ratio test sets

To measure the dedup lever directly, corpora are generated with a controllable
fraction of exactly duplicated chunks:

| Duplicate ratio | 0% | 10% | 30% | 50% | 80% |
| --- | --- | --- | --- | --- | --- |

Use the `--duplicates 0.0..0.8` sweep in `scripts/benchmark.py`. Higher
duplicate ratios should drive `IngestStats.dedup_ratio` up and storage down
without affecting retrieval quality (duplicates map to a single stored chunk).

---

## Core metrics

### Storage reduction

For any proposed config vs. the float baseline (Config A):

```
storage_reduction = 1 - (proposed_bytes / baseline_bytes)
```

Reported per lever (text compression, dedup, vector compaction) and as an
end-to-end figure for Config F.

### Retrieval quality

Against a ground-truth set of (query → relevant chunk) pairs:

- **Recall@1 / Recall@5 / Recall@10** — fraction of queries whose relevant
  chunk appears in the top 1 / 5 / 10 results.
- **MRR** — mean reciprocal rank of the first relevant hit.
- **NDCG** — normalised discounted cumulative gain (rank-weighted quality).

Quality retention is each config's metric divided by Config A's metric; the
target is ≥ 0.90–0.95 for the proposed two-stage system (Configs E/F).

### Throughput and latency

- **Ingest throughput** — chunks ingested per second.
- **Query throughput** — queries served per second.
- **Query latency percentiles** — p50 / p95 / p99, per config and mode.

### Answer quality

Optional end-to-end check of `HashMemoryEngine.answer`. With the offline
`EchoLLM` this measures whether the grounded/cited answer draws from the
correct source chunk; with a hosted LLM it can be scored for faithfulness.

---

## Success criteria

The project's stated success criteria (from the development plan):

1. **Storage:** ≥ 50% reduction vs. the float32 RAG baseline (Config A) on the
   full system (Config F), across the duplicate-ratio sweep.
2. **Quality:** ≥ 90–95% retention of baseline Recall@k / MRR / NDCG for the
   two-stage `binary_rerank` path (Configs E/F).
3. **Reproducibility:** all benchmarks run offline and deterministically via the
   `HashingEmbedder`, so a reported table can be regenerated exactly.
4. **Scalability (MVP):** correct results and workable latency through the 1M-
   chunk scale with the numpy indexes.

---

## Running the benchmarks

```bash
# Full A–F table on a synthetic corpus
.venv/bin/python -m scripts.benchmark

# Duplicate-ratio sweep
.venv/bin/python -m scripts.benchmark --duplicates 0.0
.venv/bin/python -m scripts.benchmark --duplicates 0.5
.venv/bin/python -m scripts.benchmark --duplicates 0.8
```

See `scripts/benchmark.py --help` for corpus size, duplicate ratio, and query-
count flags. The script prints a table of storage bytes, Recall@1/5/10, MRR, and
ingest/query latency (p50/p95/p99) for each configuration.
