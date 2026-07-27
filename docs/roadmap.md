# Roadmap

Phases follow the original development plan. Status reflects what actually
exists in the codebase today, marked honestly as **Done**, **Partial**, or
**Planned**.

Legend: ✅ Done · 🟡 Partial · ⬜ Planned

---

## Phase 0 — Hypothesis & methodology ✅ Done

The hypothesis (content-addressed compressed store + compact semantic retrieval
reduces RAG storage ≥ 50% while retaining ≥ 90–95% quality), the A–F baseline
configs, datasets, and metrics are documented in
[benchmark-methodology.md](benchmark-methodology.md).

## Phase 1 — Baseline float RAG ✅ Done

Full-precision float32 embeddings, exact cosine search (`FloatIndex`,
`mode="float"`), chunking, retrieval, and offline answer generation
(`EchoLLM`). This is the quality baseline (Config A).

## Phase 2 — Content-addressed storage ✅ Done

Deterministic, idempotent normalisation (`normalise.py`), BLAKE3/SHA-256 content
addressing (`hashing.py`), exact dedup by `chunk_id`, and the SQLite metadata +
blob store (`metadata.py`) with per-chunk `normalisation_version`. Verified by
`test_normalise.py`, `test_hashing.py`, `test_deduplication.py`.

## Phase 3 — Compression ✅ Done

Zstandard compression of stored chunk text (`compression.py`), with tiny/
incompressible chunks stored raw below `min_compress_size`. Exact round-trip;
`original_size` / `compressed_size` recorded per chunk. Verified by
`test_compression.py`.

## Phase 4 — Quantised embeddings ✅ Done (rerank layer)

- ✅ Full-precision float32 index shipped.
- ✅ **float16** rerank store (`quantization.FP16RerankStore`).
- ✅ **int8** scalar quantisation (`quantization.Int8RerankStore`) — the default
  compact backend; passes the Sprint 1 go/no-go (SciFact Recall@10 96.5% of
  baseline, 52.4% smaller, faster). See [`results.md`](results.md).
- ✅ **Product Quantisation (PQ)** (`quantization.PQRerankStore`, ADC scoring).

Selectable via `Config.rerank_backend = "float"|"float16"|"int8"|"pq"`; the store
is built in `pipeline.finalize()`. This closed the full-system storage blocker:
the two-stage engine keeps its quality/speed benefit without carrying full
float32 vectors. Measure with `scripts/quantization_experiment.py`.

## Phase 5 — Binary semantic codes 🟡 Partial

- ✅ **Sign-based** binary codes and seeded random-projection codes
  (`binary_codes.py`), packed `uint8`, Hamming search via XOR + popcount
  (`BinaryIndex`). Verified by `test_indexing.py`.
- ⬜ **Learned / LSH / trained** binarisation for higher-fidelity codes —
  planned.

## Phase 6 — Two-stage retrieval ✅ Done

Binary shortlist → exact float rerank (`mode="binary_rerank"`, the default),
implemented in `retrieval.py` + `reranking.py` with `first_stage_candidates`
configurable. Verified by `test_retrieval.py` (two-stage recall ≥ binary-only).

## Phase 7 — RAG answer generation 🟡 Partial

- ✅ **EchoLLM** — offline, extractive, grounded-with-citations answers; no
  network. Default for `HashMemoryEngine.answer`.
- ✅ **OpenAICompatibleLLM** — hosted answer generation via any OpenAI-compatible
  endpoint, lazily importing `openai`.
- ⬜ Additional hosted-LLM adapters and prompt/format options — planned.

## Phase 8 — Framework integrations 🟡 Partial

- ✅ **Python API** — `HashMemoryEngine` (`ingest`, `ingest_text`, `search`,
  `answer`, `stats`, `save`/`load`/`open`).
- ✅ **CLI** — `scripts/ingest.py`, `scripts/query.py`, `scripts/build_index.py`,
  `scripts/benchmark.py`.
- ✅ **OpenAI-compatible adapter** — `adapters/openai_compatible.py`.
- 🟡 **LangChain / LlamaIndex adapters** — `adapters/langchain_adapter.py` and
  `adapters/llamaindex_adapter.py` provide guarded retriever shims (import
  cleanly without the optional deps); full end-to-end validation with those
  frameworks installed is planned.
- ⬜ **REST API** service — planned.

---

## Summary

| Phase | Area | Status |
| --- | --- | --- |
| 0 | Hypothesis & methodology | ✅ Done |
| 1 | Baseline float RAG | ✅ Done |
| 2 | Content-addressed storage | ✅ Done |
| 3 | Compression | ✅ Done |
| 4 | Quantised embeddings (fp16/int8/PQ) | ✅ Done (rerank layer) |
| 5 | Binary semantic codes | 🟡 Partial (sign done; learned/LSH planned) |
| 6 | Two-stage retrieval | ✅ Done |
| 7 | RAG answer generation | 🟡 Partial (EchoLLM + OpenAI-compatible done) |
| 8 | Framework integrations | 🟡 Partial (Python + CLI + adapters; REST planned) |

## Scale & concurrency (testing-plan Phase 7 / 10) ✅ Validated to 1M

- ✅ Bulk ingestion (`ingest_documents`) — batched embed/SQLite/index; ~6–8k docs/s;
  1M chunks in ~180 s.
- ✅ Stable at 100k **and 1M** chunks; storage linear (~0.65 MB/1k), Recall@10 = 1.0
  throughout (no collapse). See [`scale.md`](scale.md).
- ✅ Thread-safe concurrent reads (SQLite lock + per-thread zstd contexts); ~3×
  throughput scaling across 16 threads, 0 errors.
- ✅ Low-latency serving: **faiss ANN backend** wired into `FloatIndex(backend="faiss")`
  (HNSW ~2 ms vs 54 ms brute-force; numpy stays the exact default). `Config.ann_backend`.
- ✅ `Config.free_float_after_quantize` reclaims the float vectors at scale (~1.5 GB at 1M).

## Reliability, integrity & security (testing-plan Phase 9 / 11) ✅ Done

- ✅ Reference-counted deletion + GC + `compact()`; shared chunks survive until the
  last owner is deleted (monotonic `vector_row` counter prevents id reuse).
- ✅ `hme verify` / `engine.verify()` — detects missing/orphan blobs, dangling refs,
  index↔metadata drift, and BLAKE3 hash mismatches. `scripts/verify.py`.
- ✅ Crash-safe writes (temp-file + fsync + atomic rename; single-transaction SQLite)
  and **storage-format versioning** (manifest; `open()` refuses incompatible stores).
- ✅ Thread-safe concurrent reads (SQLite lock + per-thread zstd contexts).
- ✅ Resource/security limits (file/document/query/decompression caps) + path-traversal,
  SQL-injection, malformed-UTF-8, and prompt-injection hardening. See
  [`reliability.md`](reliability.md).
