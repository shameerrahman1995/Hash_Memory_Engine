# Architecture

The Hash Memory Engine is an optimisation layer for RAG memory. It stores text
**once**, addressed by content, compresses it, encodes it into full-precision
and compact binary vectors, and serves it back with a fast two-stage retrieval
path. This document describes the data flow, the module map, and the technology
choices with their rationale.

---

## Ingest data flow

```
                          ┌──────────────────────────┐
                          │  Documents (.txt / .md)   │
                          │  or in-memory text        │
                          └────────────┬─────────────┘
                                       │
                                       ▼
                          ┌──────────────────────────┐
                          │  Text extraction / read   │   pipeline.ingest / ingest_text
                          └────────────┬─────────────┘
                                       │
                                       ▼
                          ┌──────────────────────────┐
                          │  Chunking (word window)   │   chunking.chunk_text
                          │  size=120, overlap=20     │
                          └────────────┬─────────────┘
                                       │  per-chunk normalised text
                                       ▼
                          ┌──────────────────────────┐
                          │  Normalise (Phase 2)      │   normalise.normalise
                          │  CRLF→LF, trim, collapse  │
                          └────────────┬─────────────┘
                                       │
                                       ▼
                          ┌──────────────────────────┐
                          │  Content hash (BLAKE3)    │   hashing.chunk_id_for
                          │  chunk_id = H(norm text)  │
                          └────────────┬─────────────┘
                                       │
                                       ▼
                          ┌──────────────────────────┐
                          │  Exact dedup              │   metadata.has_chunk /
                          │  skip if chunk_id seen     │   in-batch seen set
                          └──────┬──────────────┬──────┘
                        new chunk│              │duplicate → drop
                                 ▼              └────────────────►(skip)
              ┌──────────────────────────────────────────────┐
              │            (batched over new chunks)           │
              │                                                │
              ▼                                                ▼
  ┌────────────────────────┐                    ┌────────────────────────┐
  │ Zstandard compression  │                    │ Semantic encoder        │
  │ compression.Compressor │                    │ embeddings.get_embedder │
  │ (raw if tiny/incompr.) │                    │ Hashing | SentenceTfm   │
  └───────────┬────────────┘                    └───────────┬────────────┘
              │ compressed blob                              │ float32 (n,dim) L2-norm
              │                                              ├───────────────┐
              │                                              ▼               ▼
              │                              ┌───────────────────┐  ┌──────────────────┐
              │                              │ Float vectors     │  │ Binary codes     │
              │                              │ (float32, dim)    │  │ binary_codes.    │
              │                              │                   │  │ binarize (sign)  │
              │                              └─────────┬─────────┘  └────────┬─────────┘
              │                                        ▼                     ▼
              │                              ┌───────────────────┐  ┌──────────────────┐
              │                              │ Float index       │  │ Binary index     │
              │                              │ indexing.FloatIndex│  │ indexing.Binary  │
              │                              │ (numpy matrix)    │  │ Index (uint8)    │
              │                              └───────────────────┘  └──────────────────┘
              │                                        ▲                     ▲
              ▼                                        │  vector_row links rows to chunks
  ┌──────────────────────────────────────────────────┴──────────────────────┐
  │  Metadata store (SQLite): documents, chunks (ChunkRecord), blobs          │
  │  metadata.MetadataStore  — assigns vector_row sequentially                │
  └───────────────────────────────────────────────────────────────────────── ┘
```

The **quantised** representations noted in the plan (float16 / int8 / PQ) are a
partial/planned variant of the "Float vectors" node — see
[roadmap.md](roadmap.md), Phase 4. Today the MVP stores full-precision float32
plus sign-based binary codes.

---

## Query data flow

```
        ┌──────────────────────┐
        │  Query string         │   pipeline.search / answer
        └──────────┬───────────┘
                   ▼
        ┌──────────────────────┐
        │  Embed query          │   embedder.embed_one → float32 (dim,) L2-norm
        └──────────┬───────────┘
                   │
      ┌────────────┴───────────────────────────────────────────┐
      │                   mode = ?                              │
      │                                                         │
  mode=float             mode=binary            mode=binary_rerank (default)
      │                       │                          │
      ▼                       ▼                          ▼
┌───────────────┐   ┌───────────────────┐   ┌──────────────────────────────┐
│ FloatIndex     │   │ binarize_one →     │   │ binarize_one → BinaryIndex    │
│ .search(k)     │   │ BinaryIndex.search │   │ .search(first_stage_          │
│ cosine desc    │   │ Hamming asc        │   │ candidates=100) → shortlist   │
│                │   │ score = -distance  │   │            │                  │
│                │   │                    │   │            ▼                  │
│                │   │                    │   │ FloatReranker.rerank(shortlist,│
│                │   │                    │   │ k)  exact cosine on candidates │
└──────┬────────┘   └─────────┬─────────┘   └───────────────┬───────────────┘
       │                      │                             │
       └──────────────────────┴───────────┬─────────────────┘
                                           │ ranked vector_rows + scores
                                           ▼
                              ┌────────────────────────────┐
                              │ metadata.get_chunks_by_rows │  (input order preserved)
                              └──────────────┬─────────────┘
                                             ▼
                              ┌────────────────────────────┐
                              │ get_blob → zstd decompress   │  → original UTF-8 text
                              └──────────────┬─────────────┘
                                             ▼
                              ┌────────────────────────────┐
                              │ RetrievalResult list         │
                              └──────────────┬─────────────┘
                                             │ (answer path only)
                                             ▼
                              ┌────────────────────────────┐
                              │ Build prompt + LLM.generate  │  EchoLLM (offline) or
                              │ → AnswerResult (+ timings)   │  OpenAICompatibleLLM
                              └────────────────────────────┘
```

The LLM only ever receives the **original decompressed text** and source
labels — never hashes or internal identifiers (plan requirement).

---

## Module map (`src/hme/*.py`)

| Module | Responsibility |
| --- | --- |
| `config.py` | `Config` dataclass — every tunable knob; JSON (de)serialisation; `NORMALISATION_VERSION`. |
| `types.py` | Shared dataclasses: `Chunk`, `ChunkRecord`, `RetrievalResult`, `IngestStats`, `AnswerResult`. |
| `normalise.py` | Deterministic, idempotent text normalisation applied before hashing (Phase 2). |
| `chunking.py` | Word-based sliding-window chunker (`chunk_size`, `overlap`) producing `Chunk`s. |
| `hashing.py` | `hash_content` / `chunk_id_for` — BLAKE3 (or SHA-256) content addresses. |
| `compression.py` | `Compressor` (Zstandard) with exact round-trip compress/decompress. |
| `metadata.py` | `MetadataStore` — SQLite for `documents`, `chunks`, `blobs`; assigns `vector_row`. |
| `embeddings.py` | `Embedder` base, offline `HashingEmbedder`, optional `SentenceTransformerEmbedder`, `get_embedder`. |
| `binary_codes.py` | `binarize` / `binarize_one` / `hamming_distance` — packed sign-based binary codes. |
| `indexing.py` | `FloatIndex` (cosine) and `BinaryIndex` (Hamming) — numpy brute force, `save`/`load`. |
| `reranking.py` | `FloatReranker` — exact float rerank of a binary shortlist. |
| `retrieval.py` | `Retriever` — orchestrates embed → index search → metadata → `RetrievalResult`. |
| `llm.py` | `EchoLLM` (offline extractive) and `OpenAICompatibleLLM` (lazy `openai`). |
| `pipeline.py` | `HashMemoryEngine` — the public SDK: `ingest`, `search`, `answer`, `stats`, `save`/`load`/`open`. |
| `__init__.py` | Public exports and `__version__`. |

---

## Technology choices and rationale

| Concern | Choice | Why |
| --- | --- | --- |
| Content addressing | **BLAKE3** (`blake3`) | Very fast modern cryptographic hash; deterministic content IDs enable exact dedup. SHA-256 available as a fallback for environments that require it. |
| Compression | **Zstandard** (`zstandard`) | Strong ratio on natural-language text with fast decompression, keeping retrieval latency low. Tiny/incompressible chunks below `min_compress_size` are stored raw to avoid overhead. |
| Metadata + blobs | **SQLite** (stdlib `sqlite3`) | A store is just a couple of portable files (one DB + the index `.npz`). No server to run; transactional; the `chunks` schema is generated from `ChunkRecord` so the two never drift. |
| Vector indexes | **numpy** brute force | Zero extra dependencies, exact results, and adequate up to ~1M chunks for the MVP. Vectors are L2-normalised so cosine == dot product. |
| Compact codes | **Sign-based binary + numpy popcount** | Packed `uint8` codes shrink the shortlist stage ~32× vs float32; Hamming distance via XOR + a 256-entry popcount lookup table needs no external deps. |
| Semantic encoder | **sentence-transformers (optional)**, else **HashingEmbedder** | ST gives real semantic quality when installed; the deterministic feature-hashing fallback keeps the engine fully offline, reproducible, and testable with no model download. |
| Optional ANN | **faiss-cpu (optional)** | Can accelerate search at larger scale, but the numpy fallback is the required default so nothing breaks without it. |
| Answer generation | **EchoLLM (offline)**, optional **OpenAI-compatible** | EchoLLM produces a grounded extractive answer with zero network I/O; hosted models are opt-in via a lazily-imported `openai` client. |

All optional dependencies (`sentence-transformers`, `faiss-cpu`, `openai`) are
imported lazily inside `try/except`, so the engine installs and runs with only
`numpy`, `blake3`, and `zstandard`.
