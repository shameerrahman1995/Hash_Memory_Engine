# Reliability, integrity & security (Sprint 4)

Making the content-addressed store safe to operate: reference-counted deletion,
integrity verification, crash-safe writes, storage-format versioning,
thread-safety, and resource/security limits.

## Reference-counted deletion & garbage collection

Because chunks are content-addressed, one physical chunk can be shared by many
documents. A `document_chunks(document_id, chunk_id)` table is the authority for
reference counting:

- `engine.delete_document(doc_id)` removes the document and its references; a
  chunk is garbage-collected (chunk row + blob deleted) only when its **last**
  referencing document is removed.
- A shared chunk whose *representative* owner was deleted is re-pointed to a
  surviving owner so retrieval metadata stays valid.
- `engine.compact()` physically drops GC'd rows from the float/binary indexes to
  reclaim their storage. Retrieval is already correct before compaction —
  deleted rows are filtered because their metadata is gone.

Demonstrated (plan Phase-9): two documents ingesting identical text → one shared
chunk, refcount 2 → delete A → chunk survives at refcount 1, still retrievable →
delete B → chunk removed. Covered by `tests/test_deletion.py`.

A subtle but important fix: `vector_row` ids now come from a **monotonic
counter**, not the chunk count, so a row id is never reused after GC (which would
otherwise collide with a live index row).

## `hme verify` — integrity checking

`engine.verify()` (and `python scripts/verify.py --store DIR [--compact] [--json]`)
scans a store for every inconsistency a content-addressed system can develop:

| Check | Detects |
|-------|---------|
| `missing_blobs` | a chunk whose compressed blob is gone |
| `orphan_blobs` | a blob with no chunk row |
| `refs_to_missing_docs` / `refs_to_missing_chunks` | dangling references |
| `unreferenced_chunks` | chunks no document points to |
| `chunks_missing_from_index` / `index_rows_missing_metadata` | index ↔ metadata drift |
| `hash_mismatches` | a chunk whose text no longer hashes to its id (BLAKE3 recompute) |

Exit code 0 = clean, 1 = problems. Each injected corruption is caught
(`tests/test_verify.py`).

## Crash-safe writes & storage-format versioning

- `config.json` and `manifest.json` are written via a temp file + `fsync` +
  atomic `os.replace`, so a crash never leaves a reader with a half-written file.
- SQLite writes are single transactions (`executemany` + one commit per batch),
  so an interrupted ingest leaves no partial chunk/blob/reference rows.
- Every store carries a **manifest** recording the storage-format version and the
  normalisation / chunking / hash / embedding / binary-code / compression /
  index-format versions. `HashMemoryEngine.open()` refuses a store whose
  `storage_format_version` is incompatible with the running build, instead of
  silently mis-reading it (`tests/test_crash_safety.py`).

## Thread safety

Concurrent querying (Sprint 3) exposed two shared-mutable-state hazards, both
fixed and regression-tested:

- **SQLite** — all connection access is guarded by a re-entrant lock (was
  crashing the interpreter under concurrent reads).
- **Zstandard** — the (non-thread-safe) compressor/decompressor contexts are held
  in `threading.local`, so each thread reuses its own (was raising
  `Destination buffer too small`).

## Resource & security limits

Guardrails against malicious or malformed input (each limit `0` = unlimited),
enforced in the engine and covered by `tests/test_security.py`:

| Limit (Config) | Default | Protects against |
|----------------|--------:|------------------|
| `max_file_bytes` | 50 MB | oversized files (checked before read) |
| `max_document_chars` | 5 M | over-large single documents (before chunking) |
| `max_query_chars` | 8192 | over-long queries |
| `max_decompressed_bytes` | 32 MB | decompression bombs (bounded streaming decode) |
| `max_decompression_ratio` | 1000 | high-expansion blobs |

Additional hardening:

- **Path traversal** — directory ingest resolves real paths and skips any file or
  symlinked subdirectory that escapes the containment root.
- **SQL injection** — all queries are parameterised; a document containing
  `'; DROP TABLE chunks; --` is stored as literal data and the store stays intact.
- **Malformed UTF-8** — files are read with `errors="replace"` (no crash).
- **Prompt injection** — the engine only ever passes *retrieved text as data* to
  the LLM and never executes it; true prompt-injection defence is the LLM layer's
  responsibility (documented, tested that injected instructions are treated as
  quoted source content).

## faiss ANN backend (optional)

`FloatIndex(dim, backend="faiss")` maintains a faiss `IndexHNSWFlat`
(inner-product) alongside the exact numpy arrays — the low-latency path measured
in [`scale.md`](scale.md) (HNSW ~2 ms vs ~54 ms numpy at 1M). It is lazy/guarded
(falls back to numpy if faiss is absent) and the numpy path remains the exact,
dependency-free default; measured faiss↔numpy top-10 overlap ≈ 0.998.
