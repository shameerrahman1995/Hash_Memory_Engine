# Hash Memory Engine

**The Git-style memory layer for AI applications.**
Store knowledge once, retrieve it efficiently, use it with any LLM.

The Hash Memory Engine is a compressed, content-addressed memory engine for RAG
and LLM applications. It stores text **once** — addressed by the BLAKE3 hash of
its normalised content — compresses it with Zstandard, encodes it into both
full-precision and compact binary vectors, and serves it back through a fast
two-stage retrieval path. It runs **fully offline** out of the box.

---

## What it is / what it is NOT

**It is** an *optimisation layer for RAG memory*: content-addressed storage,
exact deduplication, compression, and compact semantic retrieval that sits
between your documents and whatever LLM you use.

**It is NOT** an LLM. It does not train or host language models. It hands
retrieved, original text (never hashes) to an LLM of your choice — or answers
locally with a small offline extractive fallback when you have no model at hand.

---

## Key features

- **BLAKE3 content addressing** — every chunk is identified by the hash of its
  normalised text, giving stable, reproducible content IDs.
- **Exact deduplication** — identical chunks are detected by content address and
  stored exactly once, across and within documents.
- **Zstandard compression** — stored text is compressed with a strong
  ratio/speed trade-off; tiny incompressible chunks are stored raw.
- **Float / quantised / binary retrieval** — full-precision float32 cosine,
  compact binary Hamming search, or the two-stage combination.
- **Two-stage binary → float rerank** — a cheap binary shortlist reranked by
  exact float cosine recovers most float accuracy at a fraction of the cost.
- **Offline-capable** — with only `numpy`, `blake3`, and `zstandard` installed,
  a deterministic hashing embedder and an offline extractive answerer keep the
  whole engine usable with no network and no model download.

---

## Install

```bash
pip install -e .
```

This installs the core dependencies (`numpy`, `blake3`, `zstandard`) — enough to
run everything offline. Optional extras add semantic quality and integrations:
`sentence-transformers` (real semantic embeddings), `faiss-cpu` (optional ANN
backend), and `openai` (hosted answer generation), installable as
`pip install -e ".[embeddings]"`, `".[faiss]"`, `".[openai]"`, or `".[all]"`.

---

## Quickstart (Python)

```python
from hme import Config, HashMemoryEngine

# Fully offline: deterministic hashing embedder, in-memory store.
engine = HashMemoryEngine(Config(store_dir=":memory:", embedding_backend="hashing"))

engine.ingest_text(
    "BLAKE3 is a fast cryptographic hash. The engine addresses every chunk by "
    "the hash of its normalised text, so duplicates are stored only once.",
    source="notes.txt",
    title="notes",
)

# Two-stage binary→float retrieval is the default mode.
results = engine.search("How are duplicate chunks handled?", top_k=3, mode="binary_rerank")
for r in results:
    print(f"{r.score:+.3f}  {r.source}: {r.text[:60]}...")

# Grounded, cited answer (offline EchoLLM by default).
ans = engine.answer("How are duplicate chunks handled?", top_k=3)
print(ans.answer)

print(engine.stats())   # storage + index footprint + dedup counts
```

For real semantic quality, install the `embeddings` extra and use
`Config(embedding_backend="sentence-transformers")` (or `"auto"`, which tries
sentence-transformers and falls back to the hashing embedder). A runnable
offline example lives at [`examples/basic_rag.py`](examples/basic_rag.py):

```bash
.venv/bin/python examples/basic_rag.py
```

---

## CLI usage

```bash
# Ingest a file or directory of .txt/.md into a persistent store
python -m scripts.ingest --store ./hme_store --path ./documents

# Query the store (modes: float | binary | binary_rerank), optionally answer
python -m scripts.query --store ./hme_store --query "your question" \
    --top-k 5 --mode binary_rerank --answer

# (Re)build and save the vector indexes for a store
python -m scripts.build_index --store ./hme_store

# Run the offline benchmark harness (see docs/benchmark-methodology.md)
python -m scripts.benchmark --duplicates 0.3
python -m scripts.benchmark --sweep
```

All CLI tools default to the offline `hashing` backend, so they run without any
model download.

---

## How it works

**Ingest pipeline** (per chunk):

```
read → normalise → chunk → BLAKE3 hash → exact dedup → zstd compress
     → embed → binary code → float index + binary index + metadata (SQLite)
```

New unique chunks are embedded in a batch, compressed, and appended to the float
index, the binary index, and the SQLite store together — kept in sync by a
sequential `vector_row` id.

**Query pipeline**:

```
embed query → binary shortlist → float rerank → fetch rows from metadata
            → decompress original text → RetrievalResult(s) → (optional) LLM answer
```

The LLM only ever receives the original decompressed text and source labels,
never hashes or internal identifiers.

See [`docs/architecture.md`](docs/architecture.md) for the full data-flow
diagrams, module map, and technology rationale, and
[`docs/storage-format.md`](docs/storage-format.md) for the on-disk format.

---

## Benchmarks

The evaluation harness, hypothesis, baseline configs (A–F), datasets, and
metrics are documented in
[`docs/benchmark-methodology.md`](docs/benchmark-methodology.md). Run it with
[`scripts/benchmark.py`](scripts/benchmark.py) — it generates a synthetic corpus
with a controllable duplicate ratio and prints storage bytes, Recall@1/5/10,
MRR, and ingest/query latency (p50/p95/p99) per configuration, fully offline.

---

## Evaluation on real datasets (BEIR)

A full evaluation harness compares the engine against a standard vector-RAG
baseline on real [BEIR](https://github.com/beir-cellar/beir) datasets. See
[`docs/testing.md`](docs/testing.md) for methodology and
[`docs/results.md`](docs/results.md) for measured results.

```bash
# Offline default (lexical hashing embedder) on the bundled tiny dataset
python scripts/evaluate.py --dataset tiny --sweep

# Real semantic quality on the full SciFact BEIR set (downloads once)
python scripts/evaluate.py --dataset scifact --download --backend sentence-transformers
```

**Measured on the full SciFact test set** (5,183 docs, 300 queries,
`all-MiniLM-L6-v2`): the float32 baseline scores Recall@10 = 0.811 / NDCG@10 =
0.656 (matching published BEIR figures), and the **full two-stage engine retains
96.5% of baseline Recall@10 (0.783) while running 41% faster**. Binary-only
retrieval reaches 68.7% storage reduction at ~79% quality, and exact
deduplication scales to 78.9% storage reduction on an 80%-duplicate corpus. The
harness reports storage, Recall@1/5/10, MRR, NDCG@10, latency percentiles,
reliability (restart + BLAKE3 integrity), and a pass/fail decision against the
plan's thresholds.

---

## Success criteria

From the development plan:

1. **Storage:** ≥ 50% reduction in RAG memory storage versus a full-precision
   float32 baseline (via dedup + compression + compact vectors).
2. **Quality:** ≥ 90–95% retention of baseline retrieval quality
   (Recall@k / MRR / NDCG) with the two-stage `binary_rerank` path.
3. **Reproducibility:** benchmarks run offline and deterministically.
4. **Scalability (MVP):** correct, workable behaviour through ~1M chunks with the
   numpy indexes.

---

## Limitations

- The offline `HashingEmbedder` is a **lexical** feature-hashing fallback — it is
  deterministic and dependency-free, but not semantically strong. Install the
  `embeddings` extra (`sentence-transformers`) for real semantic retrieval
  quality.
- The vector indexes are **numpy brute-force** for the MVP (exact, adequate to
  ~1M chunks). `faiss-cpu` is an optional acceleration but not required.
- The engine is **single-node**: one SQLite store plus numpy index files. No
  sharding, replication, or concurrent-writer coordination yet.
- Quantised (float16 / int8 / PQ) and learned-binary representations are partial
  or planned — see the roadmap.

---

## Roadmap

See [`docs/roadmap.md`](docs/roadmap.md) for the phased plan and honest
Done / Partial / Planned status of each capability.

---

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).
