# Changelog

All notable changes to the Hash Memory Engine are documented here.

## v0.1.0 — Research Preview

First public research preview: a working, benchmarked, content-addressed memory
engine for RAG/LLM applications.

### Engine
- Content-addressed chunk storage with BLAKE3 (SHA-256 optional) + exact dedup.
- Zstandard compression of stored text.
- Semantic encoding with three representation modes (float32 / quantised / binary)
  and an offline-capable deterministic hashing embedder fallback; optional
  sentence-transformers backend.
- Two-stage retrieval: binary Hamming shortlist → float/quantised rerank.
- Compact rerank backends — `float16`, `int8`, and product quantisation (PQ) —
  selectable via `Config.rerank_backend`.
- Reference-counted deletion + garbage collection, `compact()`, and an
  `engine.verify()` / `hme verify` integrity checker.
- Crash-safe writes (atomic rename + single-transaction SQLite) and
  storage-format versioning (manifest checked on open).
- Thread-safe concurrent reads; optional faiss ANN backend for scale.
- Resource/security limits (file/document/query/decompression caps) and input
  hardening (path traversal, SQL injection, malformed UTF-8, prompt injection).

### Evaluation
- BEIR-format loader, retrieval metrics (Recall@k, MRR, nDCG, precision), a
  duplicate-injection tool, and a full evaluation harness (`scripts/evaluate.py`).
- Quantisation study, multi-dataset generalisation, scale sweep to 1M chunks,
  concurrency/throughput, hard-semantic challenge set, and answer/no-answer eval.

### Headline measured results (SciFact, all-MiniLM-L6-v2)
- Float32 baseline Recall@10 0.811 / NDCG@10 0.656 (matches published BEIR).
- **HME-INT8: 96.5% of baseline Recall@10, ~42% faster, 52% smaller total storage.**
- ≥90% Recall@10 retention across SciFact, NFCorpus, ArguAna, Quora.
- Stable and linear to 1,000,000 chunks.

See `docs/results.md`, `docs/scale.md`, and `docs/reliability.md` for full numbers.
