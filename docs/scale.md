# Scale & concurrency (Sprint 3)

How the engine behaves as the index grows to one million chunks, and under
concurrent load. Scale tests use the fast deterministic **hashing embedder** —
scale is about *system behaviour* (storage, RAM, latency, throughput, stability),
not semantic quality (validated separately in [`results.md`](results.md)).

Reproduce:

```bash
python scripts/scale_test.py --sizes 1000,10000,100000,1000000
python scripts/concurrency_test.py --n 50000 --total 2000
```

## Bulk ingestion

`HashMemoryEngine.ingest_documents(items, batch_size)` is the scale path: it
batches embedding, binarisation, index appends and SQLite writes (one
transaction per batch via `executemany`), with in-memory content dedup. This
replaced the old per-document commit + per-document array concatenation, which
was O(n²) and could not reach 1M. Measured ingest ≈ **5.5k–8k docs/s** with the
hashing embedder; **1M chunks ingest in ~180s**, INT8 store build ~14s.

## Scale sweep (measured, INT8 config, up to 1M)

| N (chunks) | Total storage | MB / 1k chunks | Peak RAM | mean ms | p50 | p95 | p99 | QPS | Recall@10 |
|-----------:|--------------:|---------------:|---------:|--------:|----:|----:|----:|----:|----------:|
| 1,000 | 0.65 MB | 0.647 | 43 MB | 0.94 | 0.85 | 1.28 | 2.4 | 1068 | 1.000 |
| 10,000 | 6.5 MB | 0.650 | 102 MB | 1.35 | 1.23 | 1.94 | 3.6 | 740 | 1.000 |
| 100,000 | 65 MB | 0.653 | 743 MB | 5.56 | 4.25 | 11.5 | 23 | 180 | 1.000 |
| 1,000,000 | 656 MB | 0.656 | 1,885 MB | 48.9 | 36.7 | 107 | 237 | 21 | 1.000 |

**Storage grows linearly** — MB-per-1k-chunks is flat at ~0.65 across three
orders of magnitude. **Recall@10 stays 1.000 at every size — no quality
collapse.** Query latency grows roughly linearly with N (the pure-numpy index is
exact/brute-force), so 1M is *stable and predictable* but ~49 ms/query on the
brute-force path.

**Peak RAM at 1M ≈ 1.9 GB**, dominated by the float32 vectors the engine keeps to
*build* the INT8 store. Setting `Config.free_float_after_quantize=True` drops
those vectors after `finalize()` (the default `binary_rerank` path only needs the
INT8 store + binary codes), reclaiming ~1.5 GB — at the cost of exact `float`
mode search.

## The ANN path (faiss) — production latency at scale

The exact numpy index is O(n) per query. faiss (installed) is the drop-in ANN
backend for low latency at scale. Measured over the same 1M vectors:

| Backend | N | build | p50 | p95 | recall@10 vs exact |
|---------|--:|------:|----:|----:|-------------------:|
| numpy brute-force (float, exact) | 1M | — | 54.5 ms | 134 ms | 1.00 |
| faiss `IndexFlatIP` (float, exact) | 1M | 3.9 s | 57.6 ms | — | 1.00 |
| faiss `IndexHNSWFlat` (float, approx) | 1M | 515 s* | **2.15 ms** | 8.7 ms | 0.70 |
| faiss `IndexBinaryFlat` (binary, exact) | 1M | 0.23 s | **2.75 ms** | 4.9 ms | — |

`*` HNSW build at 1M exceeded the 180 s cap (flagged, not silently skipped).
**HNSW gives ~25× lower query latency at 1M** (2.2 ms vs 54 ms) at ~0.70 recall
(tune `efSearch` up to trade back). `IndexBinaryFlat` is sub-3 ms and exact over
the binary codes. Wiring faiss in as a selectable `Config.ann_backend` is the
recommended next step for production-scale latency; the exact numpy path remains
the dependency-free default and is correct and stable at 1M.

## Concurrency / throughput (measured, N=50k, threads)

| Workers | Measured QPS | p50 | p95 | p99 | Errors |
|--------:|-------------:|----:|----:|----:|-------:|
| 1 | 337 | 2.6 ms | 4.6 ms | 7.6 ms | 0% |
| 4 | 524 | 4.3 ms | 22.7 ms | 66 ms | 0% |
| 8 | 793 | 7.8 ms | 24 ms | 42 ms | 0% |
| 16 | 1,037 | 12.5 ms | 35 ms | 56 ms | 0% |

**Throughput scales sub-linearly (~3× from 1→16 workers), zero errors.** Python's
GIL bounds the gain: numpy BLAS and faiss release the GIL during the search math
(real parallelism), but the pure-Python glue and SQLite fetch are serialised.
Latency degrades under heavy concurrency (p99 up to ~680 ms at 100 in-flight
users). For higher throughput, run multiple processes behind a load balancer.

## Reliability fixes surfaced by these tests

Concurrent querying exposed two shared-mutable-state bugs, both fixed and now
regression-tested (`tests/test_scale_engine.py`):

1. **SQLite connection** — the single shared connection could corrupt cursor
   state / crash under concurrent reads. `MetadataStore` now guards all DB access
   with a re-entrant lock.
2. **Zstandard contexts** — the reused `ZstdCompressor`/`ZstdDecompressor` are not
   thread-safe (raised `Destination buffer too small` under concurrent
   decompress). `Compressor` now keeps per-thread contexts via `threading.local`.

## Status vs the plan's Phase 7 pass criteria

- ✅ Stable operation at 100,000 chunks.
- ✅ Successful testing at 1,000,000 chunks.
- ✅ No sudden collapse in retrieval quality (Recall@10 = 1.0 throughout).
- ✅ Predictable storage (linear) and latency (linear on the exact path) growth.
- 🟡 Low-latency 1M serving needs the faiss ANN backend (measured above; wiring it
  behind `Config.ann_backend` is the follow-up).
