# Sprint 3 — Validate scale (spec)

Engine additions available: `HashMemoryEngine.ingest_documents(items, batch_size=20000)`
where items is an iterable of `(document_id, title, text)` — the FAST bulk path
(batched embed + batched SQLite + single index append; ~19k docs/s with the
hashing embedder). `Config.rerank_backend` (float|float16|int8|pq),
`engine.finalize()`, `engine.search(query, top_k, mode, candidates)`,
`engine.stats()` (keys: chunk_count, compressed_text_bytes, metadata_bytes,
float_index_bytes, binary_index_bytes, rerank_store_bytes, semantic_index_bytes,
total_system_bytes). `from hme.eval.environment import rss_bytes` (process RSS in
bytes). `from hme.eval.metrics import evaluate_run, recall_at_k`.
`numpy.bitwise_count` accelerates the binary index. **faiss 1.13 is installed**
(`import faiss`) — use it for the ANN comparison.

Scale tests use the FAST deterministic hashing embedder (scale is about system
behaviour — storage/RAM/latency/throughput/stability — not semantic quality,
which Sprint 2 already validated). Say so in output. Python 3.9, numpy+stdlib(+faiss).

## Deliverable A — scale sweep  (scripts/scale_test.py + tests/test_scale.py)
Synthetic labelled corpus: `make_corpus(n, seed)` -> generator of
`(doc_id, title, text)` where each doc embeds a UNIQUE needle token (e.g.
`needle{i}`) plus filler; and a matching query set `{qid: text}` + qrels
`{qid: {doc_id: 1}}` for a sample of ~300 docs so Recall@10 is measurable (the
needle makes the gold doc retrievable — this checks "no quality collapse as N
grows", not semantics).

CLI: `--sizes 1000,10000,100000,1000000 --backend hashing --queries 300
--warmup 5 --runs 10 --candidates 100 --out results/scale.json --skip-faiss`.

For each size N:
1. fresh engine (rerank_backend='int8'); `ingest_documents(make_corpus(N))`; time it -> ingest docs/s & chunks/s; `finalize()` (time the int8 store build separately as "index-build time").
2. storage: engine.stats() component bytes + total; report MB.
3. peak RAM: `rss_bytes()` before/after; report peak MB (also note process RSS delta).
4. latency: WARM UP `--warmup` queries, then `--runs` * (sample of queries) measured; record per-query ms; report mean, median, std, p50, p95, p99, and a 95% CI on the mean (mean ± 1.96*std/sqrt(nobs)). Do this for mode='binary_rerank' (the product path). QPS = 1000/mean.
5. Recall@10 on the labelled query sample via build a run (aggregate to docs) + evaluate_run — assert it stays high (needle retrieval); report it so "no sudden collapse" is visible.
Print a sweep table (N | ingest docs/s | build s | total MB | MB/1k-chunks | peak RAM MB | mean ms | p50 | p95 | p99 | QPS | Recall@10) and show that storage & latency grow PREDICTABLY (roughly linear) — add a note computing MB-per-1k-chunks and ms-per-100k to show the slope.

FAISS comparison (unless --skip-faiss): at the two largest sizes that ran, build over the SAME float vectors (engine.float_index.vectors):
  - float: `faiss.IndexFlatIP` (exact) and `faiss.IndexHNSWFlat(dim, 32)` (approximate, efConstruction~40);
  - binary: `faiss.IndexBinaryFlat(bits)` and (if time) `faiss.IndexBinaryHNSW`.
Measure per-query search latency (p50/p95) for each and compare to the engine's numpy brute-force at that N. Print a table: backend | N | build s | p50 ms | p95 ms | recall@10-vs-exact (for HNSW). This shows the production ANN path (sub-ms/low-ms at 1M) vs the exact numpy default. Note HNSW is approximate; report its recall vs exact flat. If a size is too slow to build HNSW (e.g. 1M HNSW build > a few min), cap gracefully and LOG that it was skipped (no silent truncation).

RUN it: `--sizes 1000,10000,100000,1000000` (1M ~60s ingest; allow it). If 1M is infeasible in the environment, run up to 100000 and clearly log why 1M was skipped — but TRY 1M. Report REAL numbers.

tests/test_scale.py (offline, fast, sizes<=2000): ingest_documents bulk path stores each unique chunk once and dedups a repeated one; scale_test's make_corpus + a mini sweep at N=500 runs and returns Recall@10>=0.9; storage grows with N (N=1000 total > N=200 total). Keep < a few seconds.

## Deliverable B — concurrency / throughput  (scripts/concurrency_test.py)
Measure REAL throughput, not QPS-derived-from-mean-latency. Build one engine at a
fixed N (default 50000, hashing, int8), finalize. Then drive concurrent queries
with `concurrent.futures.ThreadPoolExecutor`:
  - worker counts: 1,4,8,16 ; and a separate concurrency (in-flight) sweep 1,10,50,100 users.
  - each run: submit a fixed total (e.g. 2000) queries drawn from a query pool, measure wall time -> measured QPS; collect per-request latency -> p50/p95/p99; error rate (exceptions caught / total); peak RAM (rss_bytes); CPU utilisation via psutil if importable else os.getloadavg()[0] and note the method.
Print a table: workers | measured QPS | p50 | p95 | p99 | error% | peak RAM MB. And a concurrency table: users | QPS | p50 | p95 | p99.
IMPORTANT honesty: Python has a GIL; numpy BLAS + faiss release it during search so threads DO scale somewhat, but pure-Python parts do not — STATE this and report whether the measured 70%-throughput-improvement / scaling actually holds under threads. CLI: `--n 50000 --total 2000 --workers 1,4,8,16 --users 1,10,50,100 --out results/concurrency.json`. Write JSON.

All: keep the full pytest suite green; do not edit files outside your deliverables;
report REAL measured numbers (never fabricate); log any cap/skip explicitly.
