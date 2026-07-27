"""SQLite-backed metadata store (also holds compressed chunk blobs).

This is the durable spine of the engine.  It tracks:

* ``documents`` — one row per ingested source document.
* ``chunks``    — one row per stored (deduplicated) chunk, with exactly one
                  column per :class:`~hme.types.ChunkRecord` field.
* ``blobs``     — the compressed bytes for each chunk, keyed by ``chunk_id``.

Keeping everything in a single SQLite file means a store is a couple of files
on disk (this db + the index ``.npz`` files) and is trivially portable.

Design notes
------------
* ``vector_row`` is the row index of a chunk in the float/binary index
  matrices.  It is assigned sequentially as chunks are added, so it always
  equals the number of chunks that existed *before* the insert.
  :meth:`next_vector_row` therefore just returns the current chunk count.
* :meth:`get_chunks_by_rows` returns records in the *same order* as the input
  ``rows`` list (indices come back from the vector search in ranked order, and
  the caller relies on that ordering being preserved).
* The schema for ``chunks`` is generated from the ``ChunkRecord`` field list so
  the two can never drift out of sync.
"""
from __future__ import annotations

import os
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Iterator, List, Optional

from .types import ChunkRecord


# Column order for the ``chunks`` table, derived directly from the dataclass so
# it always matches the contract in types.py.
_CHUNK_FIELDS: List[str] = list(ChunkRecord.__dataclass_fields__.keys())

# ChunkRecord fields that are integers -> declared INTEGER in SQLite.  Everything
# else is TEXT.  (chunk_id is the primary key and stays TEXT.)
_INT_FIELDS = {
    "position",
    "start",
    "end",
    "original_size",
    "compressed_size",
    "compression_level",
    "vector_row",
}


def _chunks_schema() -> str:
    """Build the ``CREATE TABLE chunks`` statement from the dataclass fields."""
    columns = []
    for name in _CHUNK_FIELDS:
        col_type = "INTEGER" if name in _INT_FIELDS else "TEXT"
        if name == "chunk_id":
            columns.append(f"{name} TEXT PRIMARY KEY")
        else:
            columns.append(f"{name} {col_type}")
    return "CREATE TABLE IF NOT EXISTS chunks (\n    " + ",\n    ".join(columns) + "\n)"


class MetadataStore:
    """SQLite metadata + blob store for the Hash Memory Engine."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path

        # Ensure the parent directory exists for on-disk databases.  ":memory:"
        # (and any path without a directory component) is left untouched.
        if db_path != ":memory:":
            parent = os.path.dirname(os.path.abspath(db_path))
            if parent:
                os.makedirs(parent, exist_ok=True)

        # ``check_same_thread=False`` lets worker threads share the connection;
        # a re-entrant lock then serialises access so concurrent reads/writes
        # cannot corrupt cursor state or crash the interpreter.  Concurrent
        # retrieval (Sprint 3) exercises this path.
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        self._create_schema()

    # ------------------------------------------------------------------ schema
    def _create_schema(self) -> None:
        cur = self._conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                document_id TEXT PRIMARY KEY,
                source      TEXT,
                title       TEXT,
                created_at  TEXT
            )
            """
        )
        cur.execute(_chunks_schema())
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS blobs (
                chunk_id TEXT PRIMARY KEY,
                data     BLOB
            )
            """
        )
        # Many-to-many document<->chunk links.  Content addressing means one
        # physical chunk can be referenced by many documents; this table is the
        # authority for reference counting and safe (garbage-collected) deletion.
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS document_chunks (
                document_id TEXT,
                chunk_id    TEXT,
                PRIMARY KEY (document_id, chunk_id)
            )
            """
        )
        # Speeds up the vector_row lookups used by get_chunks_by_rows/iter_chunks.
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_chunks_vector_row ON chunks(vector_row)"
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_docchunks_chunk ON document_chunks(chunk_id)"
        )
        # Monotonic counter for vector_row assignment.  It must never go
        # backwards, even after chunks are garbage-collected, or a new chunk
        # could reuse a row id still occupied in the index matrices.  Seed it
        # from any existing data so re-opening a store is safe.
        cur.execute(
            "CREATE TABLE IF NOT EXISTS counters (name TEXT PRIMARY KEY, value INTEGER)"
        )
        cur.execute(
            "INSERT OR IGNORE INTO counters (name, value) VALUES "
            "('vector_row', (SELECT COALESCE(MAX(vector_row) + 1, 0) FROM chunks))"
        )
        self._conn.commit()

    # --------------------------------------------------------------- documents
    def add_document(self, document_id: str, source: str, title: str) -> None:
        """Insert (or replace) a document record.

        Re-ingesting the same document is idempotent at the document level;
        chunk-level dedup is handled separately via :meth:`has_chunk`.
        """
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO documents (document_id, source, title, created_at) "
                "VALUES (?, ?, ?, ?)",
                (document_id, source, title, _now_iso()),
            )
            self._conn.commit()

    # ------------------------------------------------------------------ chunks
    def has_chunk(self, chunk_id: str) -> bool:
        """Return True if a chunk with this content address is already stored."""
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM chunks WHERE chunk_id = ? LIMIT 1", (chunk_id,)
            ).fetchone()
        return row is not None

    def add_chunk(self, record: ChunkRecord, blob: bytes) -> None:
        """Store a chunk record and its compressed blob in one transaction.

        Uses ``INSERT OR IGNORE`` so that an accidental duplicate insert (same
        ``chunk_id``) is a harmless no-op rather than an error — the store is the
        authority on dedup and the content address guarantees identical content.
        """
        values = [getattr(record, name) for name in _CHUNK_FIELDS]
        placeholders = ", ".join("?" for _ in _CHUNK_FIELDS)
        columns = ", ".join(_CHUNK_FIELDS)

        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                f"INSERT OR IGNORE INTO chunks ({columns}) VALUES ({placeholders})",
                values,
            )
            cur.execute(
                "INSERT OR IGNORE INTO blobs (chunk_id, data) VALUES (?, ?)",
                (record.chunk_id, blob),
            )
            self._conn.commit()

    def add_documents_bulk(self, docs) -> None:
        """Insert many documents in ONE transaction (``docs`` = iterable of
        ``(document_id, source, title)``).  Used by the bulk ingestion path so
        large corpora do not pay a commit per document."""
        now = _now_iso()
        with self._lock:
            self._conn.executemany(
                "INSERT OR REPLACE INTO documents (document_id, source, title, created_at) "
                "VALUES (?, ?, ?, ?)",
                [(d[0], d[1], d[2], now) for d in docs],
            )
            self._conn.commit()

    def add_chunks_bulk(self, records, blobs) -> None:
        """Insert many chunk records and their blobs in ONE transaction.

        ``records`` is a list of :class:`~hme.types.ChunkRecord`; ``blobs`` the
        matching stored bytes.  Uses ``executemany`` so a million-chunk ingest
        does not incur a commit (and disk sync) per row."""
        chunk_rows = [
            [getattr(r, name) for name in _CHUNK_FIELDS] for r in records
        ]
        placeholders = ", ".join("?" for _ in _CHUNK_FIELDS)
        columns = ", ".join(_CHUNK_FIELDS)
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN")
            cur.executemany(
                f"INSERT OR IGNORE INTO chunks ({columns}) VALUES ({placeholders})",
                chunk_rows,
            )
            cur.executemany(
                "INSERT OR IGNORE INTO blobs (chunk_id, data) VALUES (?, ?)",
                [(r.chunk_id, b) for r, b in zip(records, blobs)],
            )
            self._conn.commit()

    def all_chunk_ids(self) -> set:
        """Return the set of every stored chunk_id (used to seed in-memory dedup
        for the bulk ingestion path)."""
        with self._lock:
            return {row[0] for row in self._conn.execute("SELECT chunk_id FROM chunks")}

    def get_chunk(self, chunk_id: str) -> Optional[ChunkRecord]:
        """Fetch a single chunk record by its content address, or None."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM chunks WHERE chunk_id = ?", (chunk_id,)
            ).fetchone()
        return _row_to_record(row) if row is not None else None

    def get_blob(self, chunk_id: str) -> Optional[bytes]:
        """Fetch the compressed blob for a chunk, or None if not present."""
        with self._lock:
            row = self._conn.execute(
                "SELECT data FROM blobs WHERE chunk_id = ?", (chunk_id,)
            ).fetchone()
        if row is None:
            return None
        return bytes(row["data"])

    def get_chunks_by_rows(self, rows: List[int]) -> List[ChunkRecord]:
        """Return the chunk records for the given ``vector_row`` ids.

        The result is ordered to match the *input* ``rows`` list exactly, since
        those ids arrive already ranked by the vector search.  Missing rows are
        silently skipped.
        """
        if not rows:
            return []

        # Fetch all requested rows in one query, then re-order in Python to honour
        # the caller's ordering (SQL IN(...) does not preserve argument order).
        placeholders = ", ".join("?" for _ in rows)
        with self._lock:
            cursor = self._conn.execute(
                f"SELECT * FROM chunks WHERE vector_row IN ({placeholders})",
                list(rows),
            )
            by_row = {row["vector_row"]: _row_to_record(row) for row in cursor}
        return [by_row[r] for r in rows if r in by_row]

    def get_text(self, chunk_id: str, compressor) -> str:
        """Fetch a blob and decompress it back to the original UTF-8 text.

        ``compressor`` is any object exposing ``decompress(bytes) -> bytes``
        (i.e. :class:`hme.compression.Compressor`).  Returns "" if the chunk is
        unknown.
        """
        with self._lock:
            row = self._conn.execute(
                "SELECT b.data AS data, c.compression_algorithm AS algo "
                "FROM blobs b LEFT JOIN chunks c ON c.chunk_id = b.chunk_id "
                "WHERE b.chunk_id = ?",
                (chunk_id,),
            ).fetchone()
        if row is None:
            return ""
        blob = bytes(row["data"])
        # Chunks stored raw (Risk 3 mitigation for tiny/incompressible text) are
        # tagged with compression_algorithm "none" and must NOT be run through
        # zstd — their bytes are the original UTF-8 text.
        if row["algo"] == "none":
            return blob.decode("utf-8")
        return compressor.decompress(blob).decode("utf-8")

    def count_chunks(self) -> int:
        """Total number of chunks currently stored."""
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS n FROM chunks").fetchone()
        return int(row["n"])

    def next_vector_row(self) -> int:
        """The vector_row id the *next* added chunk should receive.

        Backed by a monotonic counter (not the chunk count) so it never reuses a
        row id after garbage collection removes chunks.
        """
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM counters WHERE name = 'vector_row'"
            ).fetchone()
        return int(row["value"]) if row is not None else 0

    def advance_vector_row(self, n: int) -> None:
        """Advance the monotonic vector_row counter by ``n`` after assigning rows."""
        if n <= 0:
            return
        with self._lock:
            self._conn.execute(
                "UPDATE counters SET value = value + ? WHERE name = 'vector_row'",
                (int(n),),
            )
            self._conn.commit()

    def iter_chunks(self) -> Iterator[ChunkRecord]:
        """Yield every chunk record in ascending ``vector_row`` order."""
        cursor = self._conn.execute("SELECT * FROM chunks ORDER BY vector_row ASC")
        for row in cursor:
            yield _row_to_record(row)

    # ----------------------------------------------------- references / deletion
    def add_refs_bulk(self, pairs) -> None:
        """Record many ``(document_id, chunk_id)`` links in one transaction.

        A reference is added for EVERY occurrence of a chunk in a document, even
        when the chunk already existed (dedup): that is what lets reference
        counting know how many documents still need the shared chunk."""
        with self._lock:
            self._conn.executemany(
                "INSERT OR IGNORE INTO document_chunks (document_id, chunk_id) "
                "VALUES (?, ?)",
                [(d, c) for (d, c) in pairs],
            )
            self._conn.commit()

    def chunk_refcount(self, chunk_id: str) -> int:
        """How many documents currently reference this chunk."""
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS n FROM document_chunks WHERE chunk_id = ?",
                (chunk_id,),
            ).fetchone()
        return int(row["n"])

    def document_ids(self) -> List[str]:
        with self._lock:
            return [r[0] for r in self._conn.execute("SELECT document_id FROM documents")]

    def delete_document(self, document_id: str) -> List[str]:
        """Delete a document and its references; return now-orphaned chunk ids.

        The chunks themselves are NOT removed here — the caller (engine) garbage
        collects the returned orphans so it can also tombstone their index rows.
        A shared chunk whose *representative* ``document_id`` was this document is
        re-pointed to a surviving owner so retrieval metadata stays valid.
        """
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN")
            # chunks this document referenced
            refed = [r[0] for r in cur.execute(
                "SELECT chunk_id FROM document_chunks WHERE document_id = ?",
                (document_id,))]
            cur.execute("DELETE FROM document_chunks WHERE document_id = ?",
                        (document_id,))
            cur.execute("DELETE FROM documents WHERE document_id = ?", (document_id,))
            orphans = []
            for cid in refed:
                remaining = cur.execute(
                    "SELECT document_id FROM document_chunks WHERE chunk_id = ? LIMIT 1",
                    (cid,)).fetchone()
                if remaining is None:
                    orphans.append(cid)
                else:
                    # keep the representative owner valid
                    cur.execute(
                        "UPDATE chunks SET document_id = ? "
                        "WHERE chunk_id = ? AND document_id = ?",
                        (remaining[0], cid, document_id))
            self._conn.commit()
        return orphans

    def delete_chunks(self, chunk_ids) -> List[int]:
        """Physically remove chunks + blobs; return their freed ``vector_row``s."""
        chunk_ids = list(chunk_ids)
        if not chunk_ids:
            return []
        with self._lock:
            cur = self._conn.cursor()
            placeholders = ", ".join("?" for _ in chunk_ids)
            rows = [int(r[0]) for r in cur.execute(
                f"SELECT vector_row FROM chunks WHERE chunk_id IN ({placeholders})",
                chunk_ids)]
            cur.execute("BEGIN")
            cur.execute(f"DELETE FROM chunks WHERE chunk_id IN ({placeholders})", chunk_ids)
            cur.execute(f"DELETE FROM blobs WHERE chunk_id IN ({placeholders})", chunk_ids)
            self._conn.commit()
        return rows

    def integrity_scan(self) -> dict:
        """Collect raw sets/counts used by the engine's ``verify()`` to detect
        inconsistencies in a content-addressed store."""
        with self._lock:
            c = self._conn
            chunk_ids = {r[0] for r in c.execute("SELECT chunk_id FROM chunks")}
            blob_ids = {r[0] for r in c.execute("SELECT chunk_id FROM blobs")}
            ref_chunk_ids = {r[0] for r in c.execute(
                "SELECT DISTINCT chunk_id FROM document_chunks")}
            ref_doc_ids = {r[0] for r in c.execute(
                "SELECT DISTINCT document_id FROM document_chunks")}
            doc_ids = {r[0] for r in c.execute("SELECT document_id FROM documents")}
            rows = [(r[0], r[1]) for r in c.execute(
                "SELECT chunk_id, vector_row FROM chunks")]
        return {
            "chunk_ids": chunk_ids,
            "blob_ids": blob_ids,
            "ref_chunk_ids": ref_chunk_ids,
            "ref_doc_ids": ref_doc_ids,
            "doc_ids": doc_ids,
            "chunk_rows": rows,
        }

    # ------------------------------------------------------------------- stats
    def storage_stats(self) -> dict:
        """Return a summary of how much space the store is using.

        Keys:
          * ``raw_text_bytes``        — sum of ``original_size`` over all chunks.
          * ``compressed_text_bytes`` — sum of ``compressed_size`` over all chunks.
          * ``metadata_bytes``        — size of the SQLite file on disk, or the
            summed length of stored blobs when the database is in-memory.
          * ``chunk_count``           — number of chunks stored.
        """
        row = self._conn.execute(
            "SELECT COUNT(*) AS n, "
            "COALESCE(SUM(original_size), 0) AS raw, "
            "COALESCE(SUM(compressed_size), 0) AS comp "
            "FROM chunks"
        ).fetchone()

        chunk_count = int(row["n"])
        raw_text_bytes = int(row["raw"])
        compressed_text_bytes = int(row["comp"])

        if self.db_path != ":memory:" and os.path.exists(self.db_path):
            metadata_bytes = os.path.getsize(self.db_path)
        else:
            # In-memory: no file to stat, so approximate with the total size of
            # the compressed blobs actually held in the database.
            blob_row = self._conn.execute(
                "SELECT COALESCE(SUM(LENGTH(data)), 0) AS total FROM blobs"
            ).fetchone()
            metadata_bytes = int(blob_row["total"])

        return {
            "raw_text_bytes": raw_text_bytes,
            "compressed_text_bytes": compressed_text_bytes,
            "metadata_bytes": metadata_bytes,
            "chunk_count": chunk_count,
        }

    # ------------------------------------------------------------------- close
    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()


# ---------------------------------------------------------------------- helpers
def _now_iso() -> str:
    """Current UTC time as an ISO-8601 string (used for created_at)."""
    return datetime.now(timezone.utc).isoformat()


def _row_to_record(row: sqlite3.Row) -> ChunkRecord:
    """Rebuild a ChunkRecord from a ``chunks`` table row."""
    return ChunkRecord(**{name: row[name] for name in _CHUNK_FIELDS})
