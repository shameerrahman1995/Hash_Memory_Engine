# Storage format

A persisted Hash Memory Engine store is a directory (`Config.store_dir`,
default `./hme_store`) containing just a few files:

```
hme_store/
├── metadata.sqlite       # documents, chunks, and compressed blobs  (Config.db_filename)
├── float.index.npz       # full-precision float32 vectors           (Config.float_index_filename)
├── binary.index.npz      # packed uint8 binary codes                (Config.binary_index_filename)
└── config.json           # the serialised Config used to build it
```

Everything durable lives in `metadata.sqlite`; the two `.npz` files hold the
searchable vector matrices, and `config.json` records the exact configuration so
the store can be reopened with `HashMemoryEngine.open(store_dir)`.

> When `store_dir` is `None` or `":memory:"`, the SQLite database is in-memory
> and `save()`/`load()` are disabled — this is what the offline test suite and
> `examples/basic_rag.py` use.

---

## SQLite schema (`metadata.sqlite`)

### `documents`

One row per ingested source document.

| Column | Type | Notes |
| --- | --- | --- |
| `document_id` | TEXT PRIMARY KEY | `BLAKE3(source)[:16]` by default, or a caller-supplied id. |
| `source` | TEXT | File path or logical source name. |
| `title` | TEXT | Human-readable title (file basename by default). |
| `created_at` | TEXT | ISO-8601 UTC timestamp. |

Re-ingesting the same document is idempotent at the document level
(`INSERT OR REPLACE`); chunk-level dedup is handled separately.

### `chunks`

One row per **stored, deduplicated** chunk. The columns are generated directly
from the `ChunkRecord` dataclass, so the schema can never drift from the code.

| Column | Type | Meaning |
| --- | --- | --- |
| `chunk_id` | TEXT PRIMARY KEY | Content address = `BLAKE3(normalised_text)` hex digest. |
| `document_id` | TEXT | Owning document. |
| `source` | TEXT | Source path/name (denormalised for fast result building). |
| `title` | TEXT | Title (denormalised). |
| `position` | INTEGER | 0-based chunk index within the document. |
| `start` | INTEGER | Start word offset within the document. |
| `end` | INTEGER | End word offset within the document. |
| `original_size` | INTEGER | Bytes of the raw UTF-8 chunk text. |
| `compressed_size` | INTEGER | Bytes actually stored in `blobs` (may equal `original_size` if stored raw). |
| `compression_algorithm` | TEXT | e.g. `"zstd"`. |
| `compression_level` | INTEGER | Zstandard level used (1–22). |
| `normalisation_version` | TEXT | Normalisation rule-set version that produced `chunk_id` (e.g. `"1.0"`). |
| `hash_algorithm` | TEXT | `"blake3"` or `"sha256"`. |
| `vector_row` | INTEGER | Row index of this chunk in the float/binary index matrices. |
| `created_at` | TEXT | ISO-8601 UTC timestamp. |

An index on `vector_row` (`idx_chunks_vector_row`) speeds up the lookups used by
`get_chunks_by_rows` and `iter_chunks`.

### `blobs`

The compressed (or raw) bytes for each chunk.

| Column | Type | Notes |
| --- | --- | --- |
| `chunk_id` | TEXT PRIMARY KEY | Same content address as in `chunks`. |
| `data` | BLOB | Zstandard-compressed UTF-8 text, or the raw bytes for tiny/incompressible chunks below `min_compress_size`. |

To recover text: `get_blob(chunk_id)` → `Compressor.decompress(...)` →
`.decode("utf-8")`.

---

## Linking blobs and vectors: `vector_row`

`vector_row` is the join key between SQLite and the vector matrices. It is
assigned **sequentially from zero with no gaps** as unique chunks are added
(`next_vector_row()` simply returns the current chunk count). This gives a clean
bidirectional mapping:

```
                       chunk_id (BLAKE3 of normalised text)
                                    │
        ┌───────────────────────────┼───────────────────────────┐
        ▼                           ▼                            ▼
  chunks table              blobs table                   vector_row = k
  (metadata + vector_row)   data = zstd(text)                    │
                                                     ┌────────────┴───────────┐
                                                     ▼                        ▼
                                          float.index.npz row k     binary.index.npz row k
                                          (float32 vector)          (uint8 packed code)
```

During retrieval the vector search returns a list of `vector_row` ids in ranked
order. `metadata.get_chunks_by_rows(rows)` returns the matching `ChunkRecord`s
**in that same order**, and each record's `chunk_id` is used to fetch and
decompress its blob. Rows, float vectors, and binary codes are always aligned
because they are appended together in `pipeline._ingest_text`.

---

## Index files

Both indexes are pure-numpy and persist via `np.savez`.

### `float.index.npz` — `FloatIndex`

Stores the L2-normalised **float32** vectors (shape `(N, dim)`) together with
their `vector_row` ids. Search is exact cosine similarity (dot product, since
vectors are normalised), returning `(rows, scores)` sorted descending. Also used
by the reranker via `vectors_for_rows(rows)`.

### `binary.index.npz` — `BinaryIndex`

Stores the packed **uint8** binary codes (shape `(N, binary_bits // 8)`, e.g.
`256 bits → 32 bytes`) with their `vector_row` ids. Search computes Hamming
distance via XOR + popcount and returns `(rows, distances)` sorted ascending.
The binary index is roughly `dim*4 / (binary_bits/8)` times smaller than the
float index (≈ 48× at `dim=384`, `binary_bits=256`), which is what makes the
first-stage shortlist cheap.

Both files are rewritten in full by `HashMemoryEngine.save()`; the SQLite blobs
persist as they are written.

---

## `config.json`

`HashMemoryEngine.save()` writes `Config.to_json()` (indented, key-sorted) so a
store is self-describing. `HashMemoryEngine.open(store_dir)` reads it back with
`Config.from_json(...)`, overrides `store_dir` to the opened path, then loads the
`.npz` indexes. If `config.json` is absent, a default `Config` pointed at the
directory is used.

---

## Content addressing and normalisation

The content address of a chunk is:

```
chunk_id = BLAKE3(normalise(chunk_text).encode("utf-8"))   # hex digest
```

Normalisation runs **before** hashing so that byte-level differences that carry
no meaning collapse to the same address, giving robust exact dedup. The rules
(`normalise.normalise`, Phase 2) are deliberately conservative — whitespace and
line structure only, never semantic content:

1. Convert CRLF and lone CR line endings to LF.
2. Strip trailing whitespace from every line.
3. Collapse runs of more than one blank line to a single blank line.
4. Strip leading and trailing blank lines.

No lowercasing and no punctuation stripping, so the decompressed original stays
faithful. The rules are **idempotent**: `normalise(normalise(x)) == normalise(x)`.

### Versioning

The active rule-set is identified by `NORMALISATION_VERSION` (currently `"1.0"`,
defined in `config.py`) and stored per chunk in `chunks.normalisation_version`.
Because the version travels with every record, any `chunk_id` can always be
traced back to the exact rules that produced it. When the normalisation rules
change, bump `NORMALISATION_VERSION`: chunks written under the old version keep
their recorded version, and content addresses computed under the new rules will
(intentionally) differ, so the two generations never collide silently.
