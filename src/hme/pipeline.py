"""The Hash Memory Engine — public SDK.

This orchestrates the full ingest and query pipeline described in the
development plan (Phases 1-7):

    read -> normalise -> chunk -> BLAKE3 hash -> exact dedup -> zstd compress
         -> embed -> binary code -> float index + binary index + metadata

and, on query:

    embed query -> binary shortlist -> float rerank -> decompress -> answer.
"""
from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timezone
from typing import List, Optional

import numpy as np

from .config import Config, default_config
from .types import Chunk, ChunkRecord, RetrievalResult, IngestStats, AnswerResult
from .normalise import normalise
from .chunking import chunk_text
from .hashing import hash_content, chunk_id_for
from .compression import Compressor
from .metadata import MetadataStore
from .embeddings import get_embedder
from .binary_codes import binarize
from .indexing import FloatIndex, BinaryIndex
from .retrieval import Retriever
from .llm import EchoLLM

_TEXT_EXTENSIONS = {".txt", ".md", ".markdown", ".text"}


def _now() -> str:
    # Timezone-aware UTC timestamp; avoids the deprecated naive utcnow().
    return datetime.now(timezone.utc).isoformat()


def _within(root_real: str, candidate: str) -> bool:
    """True if ``candidate`` resolves (following symlinks) to a path inside
    ``root_real``.  Used to reject path-traversal / escaping symlinks during a
    directory ingest.  ``root_real`` must already be a realpath."""
    target = os.path.realpath(candidate)
    # os.path.commonpath raises on mixed drives / relative-vs-absolute; be
    # conservative and treat any such error as "not contained".
    try:
        return os.path.commonpath([root_real, target]) == root_real
    except ValueError:
        return False


class HashMemoryEngine:
    """Compressed, content-addressed memory engine for RAG / LLM applications."""

    def __init__(self, config: Optional[Config] = None):
        self.config = config or default_config()

        # Resolve where persistent state lives.  ":memory:" keeps everything in
        # RAM, which is what the offline test-suite uses.
        self._in_memory = self.config.store_dir in (None, ":memory:")
        if self._in_memory:
            db_path = ":memory:"
        else:
            os.makedirs(self.config.store_dir, exist_ok=True)
            db_path = os.path.join(self.config.store_dir, self.config.db_filename)

        self.metadata = MetadataStore(db_path)
        # The compressor enforces the decompression-bomb ceilings from config
        # (0 == unlimited, so default stores keep byte-exact round-trips).
        self.compressor = Compressor(
            self.config.compression_level,
            max_output_bytes=self.config.max_decompressed_bytes,
            max_ratio=self.config.max_decompression_ratio,
        )
        self.embedder = get_embedder(self.config)

        # The embedder may report a different real dimension than the config
        # default (e.g. when a sentence-transformer model loads).  Trust it.
        self.dim = self.embedder.dim
        self.nbytes = self.config.binary_bits // 8

        self.float_index = FloatIndex(self.dim)
        self.binary_index = BinaryIndex(self.nbytes)
        self.rerank_store = None   # built by finalize() for quantised backends
        # Serialises writers: the in-memory numpy indexes and the row counter are
        # not safe under concurrent mutation, so all ingest/finalize/compact write
        # paths take this lock.  Reads stay concurrent (guarded separately in the
        # metadata store + per-thread zstd contexts).
        self._write_lock = threading.RLock()

        self.retriever = Retriever(
            self.config, self.metadata, self.embedder,
            self.float_index, self.binary_index, self.compressor,
        )

    # ---------------------------------------------------- security / limits
    def _check_document_chars(self, text: str, label: str = "document") -> None:
        """Reject an over-large single document before it is chunked.

        A pathologically large document would otherwise be chunked, embedded and
        stored, consuming unbounded CPU/memory.  ``max_document_chars`` == 0
        disables the guard (unlimited)."""
        limit = self.config.max_document_chars
        if limit and len(text) > limit:
            raise ValueError(
                "%s too large: %d characters exceeds max_document_chars=%d"
                % (label, len(text), limit))

    def _check_query_chars(self, query: str) -> None:
        """Reject an over-long query.  ``max_query_chars`` == 0 disables it."""
        limit = self.config.max_query_chars
        if query is not None and limit and len(query) > limit:
            raise ValueError(
                "query too long: %d characters exceeds max_query_chars=%d"
                % (len(query), limit))

    # ------------------------------------------------------------------ ingest
    def ingest(self, path: str) -> IngestStats:
        """Ingest a single .txt/.md file or every such file under a directory."""
        files: List[str] = []
        if os.path.isdir(path):
            # Containment root: everything we read must resolve to a real path
            # inside this directory.  This neutralises path-traversal via
            # symlinks that escape the tree (development plan Phase-11 security).
            root_real = os.path.realpath(path)
            for root, dirs, names in os.walk(path, followlinks=False):
                # Do not descend into symlinked directories that escape the root.
                dirs[:] = [
                    d for d in dirs
                    if _within(root_real, os.path.join(root, d))
                ]
                for name in sorted(names):
                    if os.path.splitext(name)[1].lower() not in _TEXT_EXTENSIONS:
                        continue
                    fp = os.path.join(root, name)
                    # Skip any entry (e.g. a symlink) whose real target lands
                    # outside the containment root.
                    if not _within(root_real, fp):
                        continue
                    files.append(fp)
            files.sort()
        elif os.path.isfile(path):
            files.append(path)
        else:
            raise FileNotFoundError(path)

        stats = IngestStats()
        start = time.perf_counter()
        for fp in files:
            self._check_file_size(fp)
            with open(fp, "r", encoding="utf-8", errors="replace") as fh:
                text = fh.read()
            title = os.path.splitext(os.path.basename(fp))[0]
            fstats = self._ingest_text(text, source=fp, title=title)
            _merge_stats(stats, fstats)
        stats.seconds = time.perf_counter() - start
        return stats

    def _check_file_size(self, fp: str) -> None:
        """Reject a file larger than ``max_file_bytes`` (0 == unlimited).

        Checked via ``os.path.getsize`` *before* the file is read, so an
        oversized file never gets slurped into memory."""
        limit = self.config.max_file_bytes
        if not limit:
            return
        size = os.path.getsize(fp)
        if size > limit:
            raise ValueError(
                "file too large: %s is %d bytes, exceeding max_file_bytes=%d"
                % (fp, size, limit))

    def ingest_text(self, text: str, source: str,
                    title: Optional[str] = None,
                    document_id: Optional[str] = None) -> IngestStats:
        start = time.perf_counter()
        stats = self._ingest_text(text, source=source, title=title or source,
                                  document_id=document_id)
        stats.seconds = time.perf_counter() - start
        return stats

    def _ingest_text(self, text: str, source: str, title: str,
                     document_id: Optional[str] = None) -> IngestStats:
        # Enforce the per-document size ceiling BEFORE any chunking / embedding.
        self._check_document_chars(text)
        # Serialise writers so concurrent ingest cannot corrupt the numpy indexes.
        with self._write_lock:
            return self._ingest_text_locked(text, source, title, document_id)

    def _ingest_text_locked(self, text: str, source: str, title: str,
                            document_id: Optional[str] = None) -> IngestStats:
        stats = IngestStats(documents=1)

        document_id = document_id or hash_content(source, self.config.hash_algorithm)[:16]
        self.metadata.add_document(document_id, source, title)

        chunks: List[Chunk] = chunk_text(
            text, self.config.chunk_size, self.config.chunk_overlap)

        # First pass: identify NEW unique chunks (exact dedup by content hash),
        # de-duplicating both against the store and within this document.  Every
        # (document, chunk) pair — new or duplicate — becomes a reference so
        # deletion can reference-count shared chunks.
        new_texts: List[str] = []
        new_meta: List[tuple] = []   # (chunk_id, chunk)
        seen_in_batch = set()
        refs = []                    # (document_id, chunk_id)

        for chunk in chunks:
            stats.chunks_seen += 1
            cid = chunk_id_for(chunk.text, self.config.hash_algorithm)
            refs.append((document_id, cid))
            if cid in seen_in_batch or self.metadata.has_chunk(cid):
                stats.duplicate_chunks += 1
                continue
            seen_in_batch.add(cid)
            new_texts.append(chunk.text)
            new_meta.append((cid, chunk))

        if not new_texts:
            self.metadata.add_refs_bulk(refs)
            return stats

        # Second pass: embed all new chunks in one batch, derive binary codes.
        vectors = self.embedder.embed(new_texts).astype("float32")
        codes = binarize(vectors, self.config.binary_bits,
                         method=self.config.binary_method)

        start_row = self.metadata.next_vector_row()
        rows = np.arange(start_row, start_row + len(new_texts), dtype=np.int64)

        for i, (cid, chunk) in enumerate(new_meta):
            raw = chunk.text.encode("utf-8")
            blob = self.compressor.compress(raw)
            algorithm = self.compressor.algorithm
            if len(raw) < self.config.min_compress_size and len(blob) >= len(raw):
                # Tiny/incompressible chunk (Risk 3): store raw and tag it "none"
                # so the read path skips zstd entirely.
                blob = raw
                algorithm = "none"
            record = ChunkRecord(
                chunk_id=cid,
                document_id=document_id,
                source=source,
                title=title,
                position=chunk.position,
                start=chunk.start,
                end=chunk.end,
                original_size=len(raw),
                compressed_size=len(blob),
                compression_algorithm=algorithm,
                compression_level=self.config.compression_level,
                normalisation_version=self.config.normalisation_version,
                hash_algorithm=self.config.hash_algorithm,
                vector_row=int(rows[i]),
                created_at=_now(),
            )
            self.metadata.add_chunk(record, blob)
            stats.unique_chunks += 1
            stats.raw_text_bytes += record.original_size
            stats.compressed_text_bytes += record.compressed_size

        self.metadata.advance_vector_row(len(new_texts))
        self.metadata.add_refs_bulk(refs)
        self.float_index.add(rows, vectors)
        self.binary_index.add(rows, codes)
        return stats

    def _make_blob(self, text: str):
        """Compress a chunk, applying the tiny/incompressible raw-store rule.

        Returns ``(blob, algorithm, raw_len)``.
        """
        raw = text.encode("utf-8")
        blob = self.compressor.compress(raw)
        algorithm = self.compressor.algorithm
        if len(raw) < self.config.min_compress_size and len(blob) >= len(raw):
            blob = raw
            algorithm = "none"
        return blob, algorithm, len(raw)

    def ingest_documents(self, items, batch_size: int = 20000) -> IngestStats:
        """Bulk-ingest an iterable of ``(document_id, title, text)`` efficiently.

        This is the scale path: it batches embedding, binarisation, index
        appends and (crucially) SQLite writes so a million-chunk corpus does not
        pay a commit-per-chunk or an O(n^2) array concatenation.  Exact content
        dedup is preserved via an in-memory set of known chunk ids (seeded from
        the store), so it is correct for both fresh and incremental ingests.
        """
        stats = IngestStats()
        start = time.perf_counter()
        known = self.metadata.all_chunk_ids()   # in-memory dedup set

        doc_buf = []          # (document_id, source, title)
        texts_buf = []        # chunk texts to embed
        meta_buf = []         # (chunk_id, chunk, document_id, source, title)
        refs_buf = []         # (document_id, chunk_id) for every occurrence

        def flush():
            with self._write_lock:
                _flush_locked()

        def _flush_locked():
            if refs_buf:
                self.metadata.add_refs_bulk(refs_buf)
                refs_buf.clear()
            if doc_buf:
                self.metadata.add_documents_bulk(doc_buf)
                doc_buf.clear()
            if not texts_buf:
                return
            vectors = self.embedder.embed(texts_buf).astype("float32")
            codes = binarize(vectors, self.config.binary_bits,
                             method=self.config.binary_method)
            start_row = self.metadata.next_vector_row()
            records, blobs = [], []
            for i, (cid, chunk, doc_id, source, title) in enumerate(meta_buf):
                blob, algorithm, raw_len = self._make_blob(chunk.text)
                records.append(ChunkRecord(
                    chunk_id=cid, document_id=doc_id, source=source, title=title,
                    position=chunk.position, start=chunk.start, end=chunk.end,
                    original_size=raw_len, compressed_size=len(blob),
                    compression_algorithm=algorithm,
                    compression_level=self.config.compression_level,
                    normalisation_version=self.config.normalisation_version,
                    hash_algorithm=self.config.hash_algorithm,
                    vector_row=start_row + i, created_at=_now(),
                ))
                blobs.append(blob)
                stats.raw_text_bytes += raw_len
                stats.compressed_text_bytes += len(blob)
            self.metadata.add_chunks_bulk(records, blobs)
            self.metadata.advance_vector_row(len(records))
            rows = np.arange(start_row, start_row + len(records), dtype=np.int64)
            self.float_index.add(rows, vectors)
            self.binary_index.add(rows, codes)
            stats.unique_chunks += len(records)
            texts_buf.clear()
            meta_buf.clear()

        for document_id, title, text in items:
            # Reject the offending item before it is chunked (the flush buffers
            # would otherwise carry its oversized chunks into the batch).
            self._check_document_chars(
                text, label="document %r" % (document_id or title or "?"))
            stats.documents += 1
            document_id = document_id or hash_content(
                text, self.config.hash_algorithm)[:16]
            title = title or document_id
            doc_buf.append((document_id, document_id, title))
            for chunk in chunk_text(text, self.config.chunk_size,
                                    self.config.chunk_overlap):
                stats.chunks_seen += 1
                cid = chunk_id_for(chunk.text, self.config.hash_algorithm)
                refs_buf.append((document_id, cid))
                if cid in known:
                    stats.duplicate_chunks += 1
                    continue
                known.add(cid)
                texts_buf.append(chunk.text)
                meta_buf.append((cid, chunk, document_id, document_id, title))
            if len(texts_buf) >= batch_size:
                flush()
        flush()

        stats.seconds = time.perf_counter() - start
        return stats

    def finalize(self) -> None:
        """Build the compact rerank store when a quantised backend is selected.

        For ``rerank_backend != "float"`` this quantises the accumulated float32
        vectors (FP16 / INT8 / PQ) into a much smaller rerank store and wires it
        into the retriever, so the two-stage ``binary_rerank`` path keeps its
        quality benefit without the engine carrying full float32 vectors.
        """
        with self._write_lock:
            return self._finalize_locked()

    def _finalize_locked(self) -> None:
        backend = getattr(self.config, "rerank_backend", "float")
        if backend == "float" or self.float_index.size == 0:
            return None
        from .quantization import make_rerank_store

        rows = np.asarray(self.float_index.rows, dtype=np.int64)
        vectors = np.asarray(self.float_index.vectors, dtype=np.float32)
        kwargs = {"m": self.config.pq_m} if backend == "pq" else {}
        store = make_rerank_store(backend, self.dim, **kwargs)
        store.build(rows, vectors)
        self.rerank_store = store
        self.retriever.rerank_store = store

        # Optionally reclaim the float32 vectors now that the compact store
        # holds the rerank information (big RAM win at scale; disables float mode).
        if getattr(self.config, "free_float_after_quantize", False):
            from .reranking import FloatReranker
            self.float_index = FloatIndex(self.dim)
            self.retriever.float_index = self.float_index
            # Rebind the exact reranker too, else it keeps the old vectors alive.
            self.retriever._reranker = FloatReranker(self.float_index)
            self._float_freed = True
        return None

    # ------------------------------------------------------------------ query
    def search(self, query: str, top_k: Optional[int] = None,
               mode: Optional[str] = None,
               candidates: Optional[int] = None) -> List[RetrievalResult]:
        """Search the store. ``candidates`` overrides the binary shortlist size
        for this call (two-stage modes); defaults to config.first_stage_candidates."""
        self._check_query_chars(query)
        return self.retriever.search(query, top_k=top_k, mode=mode,
                                     candidates=candidates)

    def answer(self, query: str, top_k: Optional[int] = None,
               mode: Optional[str] = None, llm=None) -> AnswerResult:
        llm = llm if llm is not None else EchoLLM()

        t0 = time.perf_counter()
        results = self.search(query, top_k=top_k, mode=mode)
        retrieval_seconds = time.perf_counter() - t0

        # No-answer guard: refuse when nothing was retrieved, or when the best
        # similarity is below the configured floor (Phase 8 missing-answer test).
        effective_mode = mode if mode is not None else self.config.default_mode
        threshold = float(getattr(self.config, "answer_min_score", 0.0) or 0.0)
        top_score = max((r.score for r in results), default=None)
        should_refuse = (not results) or (
            threshold > 0.0
            and effective_mode != "binary"      # raw Hamming isn't a similarity
            and top_score is not None
            and top_score < threshold
        )
        if should_refuse:
            return AnswerResult(
                answer=self.config.refusal_message,
                sources=[],
                chunk_ids=[],
                scores=[r.score for r in results],
                retrieval_seconds=retrieval_seconds,
                generation_seconds=0.0,
            )

        system = (
            "You are a helpful assistant. Answer the user's question using ONLY "
            "the provided source chunks. Cite sources by their number. If the "
            "answer is not in the sources, say so."
        )
        context_parts = []
        for i, r in enumerate(results):
            context_parts.append(f"[Source {i + 1}: {r.source}]\n{r.text}")
        context = "\n\n".join(context_parts)

        t1 = time.perf_counter()
        answer_text = llm.generate(system, context, query)
        generation_seconds = time.perf_counter() - t1

        return AnswerResult(
            answer=answer_text,
            sources=[r.source for r in results],
            chunk_ids=[r.chunk_id for r in results],
            scores=[r.score for r in results],
            retrieval_seconds=retrieval_seconds,
            generation_seconds=generation_seconds,
        )

    # ------------------------------------------------- deletion / maintenance
    def delete_document(self, document_id: str) -> dict:
        """Delete a document and garbage-collect any chunks it solely owned.

        Reference counting: a chunk shared by several documents survives until
        the *last* referencing document is deleted (development plan Phase-9
        deletion semantics).  Returns a small report.
        """
        with self._write_lock:
            orphans = self.metadata.delete_document(document_id)
            freed_rows = self.metadata.delete_chunks(orphans) if orphans else []
        # The orphans' vectors remain in the numpy indexes until compact(); the
        # retriever already drops rows whose metadata is gone, so results stay
        # correct in the meantime.
        return {
            "document_id": document_id,
            "orphan_chunks_removed": len(orphans),
            "freed_rows": len(freed_rows),
        }

    def compact(self) -> dict:
        """Physically drop garbage-collected rows from the in-memory indexes.

        Retrieval is already correct without this (deleted rows are filtered),
        but compaction reclaims their vector/binary/rerank storage."""
        with self._write_lock:
            return self._compact_locked()

    def _compact_locked(self) -> dict:
        surviving = {int(r.vector_row) for r in self.metadata.iter_chunks()}
        f_removed = self.float_index.keep(surviving)
        b_removed = self.binary_index.keep(surviving)
        if self.rerank_store is not None and hasattr(self.rerank_store, "keep"):
            try:
                self.rerank_store.keep(surviving)
            except Exception:
                # Rerank store is rebuildable from float vectors via finalize();
                # if it cannot filter in place, leave it (results stay correct
                # because retrieval drops deleted rows anyway).
                pass
        return {"float_rows_removed": f_removed, "binary_rows_removed": b_removed,
                "surviving": len(surviving)}

    def verify(self) -> dict:
        """Check content-addressed store integrity (development plan Phase-11).

        Detects: missing blobs, orphan blobs, chunks missing from the vector
        index, index rows missing metadata, hash mismatches (recomputed BLAKE3
        != stored id), invalid document references, and unreferenced chunks.
        Returns a report; ``ok`` is True when no problems are found.
        """
        from .hashing import chunk_id_for
        from .normalise import normalise

        scan = self.metadata.integrity_scan()
        index_rows = {int(r) for r in self.float_index.rows.tolist()} \
            if self.float_index.size else set()
        binary_rows = {int(r) for r in self.binary_index.rows.tolist()} \
            if self.binary_index.size else set()

        chunk_rows = {cid: int(vr) for (cid, vr) in scan["chunk_rows"]}
        problems = {
            "missing_blobs": sorted(scan["chunk_ids"] - scan["blob_ids"]),
            "orphan_blobs": sorted(scan["blob_ids"] - scan["chunk_ids"]),
            "refs_to_missing_docs": sorted(scan["ref_doc_ids"] - scan["doc_ids"]),
            "refs_to_missing_chunks": sorted(scan["ref_chunk_ids"] - scan["chunk_ids"]),
            "unreferenced_chunks": sorted(scan["chunk_ids"] - scan["ref_chunk_ids"]),
            "chunks_missing_from_index": [],
            "index_rows_missing_metadata": [],
            "hash_mismatches": [],
        }
        # index <-> metadata row consistency (only when float vectors are kept)
        if self.float_index.size or self.binary_index.size:
            live_rows = index_rows or binary_rows
            meta_rows = set(chunk_rows.values())
            problems["chunks_missing_from_index"] = sorted(meta_rows - live_rows)
            problems["index_rows_missing_metadata"] = sorted(live_rows - meta_rows)
        # content-address integrity: recompute BLAKE3(normalise(text)) == id
        for cid in scan["chunk_ids"]:
            text = self.metadata.get_text(cid, self.compressor)
            if chunk_id_for(normalise(text), self.config.hash_algorithm) != cid:
                problems["hash_mismatches"].append(cid)

        ok = all(len(v) == 0 for v in problems.values())
        return {"ok": ok, "problems": problems,
                "counts": {"documents": len(scan["doc_ids"]),
                           "chunks": len(scan["chunk_ids"]),
                           "blobs": len(scan["blob_ids"])}}

    # ------------------------------------------------------------------ stats
    def stats(self) -> dict:
        s = self.metadata.storage_stats()
        # Estimated in-memory footprint of the indexes.
        float_bytes = self.float_index.size * self.dim * 4
        binary_bytes = self.binary_index.size * self.nbytes
        # The rerank store replaces the float vectors when a quantised backend
        # is active; report its real footprint (0 when using plain float).
        rerank_bytes = self.rerank_store.nbytes() if self.rerank_store is not None else 0
        # The semantic index is the binary codes plus whatever rerank vectors
        # the engine actually needs to carry.
        semantic_index_bytes = binary_bytes + (
            rerank_bytes if self.rerank_store is not None else float_bytes
        )
        s.update({
            "float_index_bytes": int(float_bytes),
            "binary_index_bytes": int(binary_bytes),
            "rerank_backend": getattr(self.config, "rerank_backend", "float"),
            "rerank_store_bytes": int(rerank_bytes),
            "semantic_index_bytes": int(semantic_index_bytes),
            "embedding_dim": self.dim,
            "binary_bits": self.config.binary_bits,
            "embedder": getattr(self.embedder, "name", type(self.embedder).__name__),
            "total_system_bytes": int(
                s.get("compressed_text_bytes", 0)
                + s.get("metadata_bytes", 0)
                + semantic_index_bytes
            ),
        })
        return s

    # ------------------------------------------------------------------ persist
    def manifest(self) -> dict:
        """Explicit versions of every format that determines cross-store
        compatibility.  Written on save and validated on open so a store can
        never be silently mis-read by an incompatible build (Phase-9)."""
        from . import config as _cfg
        return {
            "storage_format_version": _cfg.STORAGE_FORMAT_VERSION,
            "normalisation_version": self.config.normalisation_version,
            "chunking_version": _cfg.CHUNKING_VERSION,
            "hash_algorithm": self.config.hash_algorithm,
            "embedding_model": self.config.embedding_model,
            "embedding_backend": self.config.embedding_backend,
            "embedding_dim": int(self.dim),
            "binary_method": _cfg.BINARY_METHOD_VERSION,
            "binary_bits": int(self.config.binary_bits),
            "compression": self.config.compression_algorithm,
            "rerank_backend": self.config.rerank_backend,
            "index_format": "npz-v1",
        }

    def _atomic_write(self, path: str, data: str) -> None:
        """Write text via a temp file + atomic rename (crash-safe: a reader
        never sees a half-written file)."""
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)

    def save(self) -> None:
        if self._in_memory:
            raise RuntimeError("Cannot save an in-memory engine (store_dir=':memory:').")
        os.makedirs(self.config.store_dir, exist_ok=True)
        self._atomic_write(
            os.path.join(self.config.store_dir, "config.json"), self.config.to_json())
        self._atomic_write(
            os.path.join(self.config.store_dir, "manifest.json"),
            json.dumps(self.manifest(), indent=2, sort_keys=True))
        self.float_index.save(
            os.path.join(self.config.store_dir, self.config.float_index_filename))
        self.binary_index.save(
            os.path.join(self.config.store_dir, self.config.binary_index_filename))
        # Metadata + blobs already persist in the sqlite file.

    def load(self) -> None:
        if self._in_memory:
            raise RuntimeError("Cannot load an in-memory engine.")
        fpath = os.path.join(self.config.store_dir, self.config.float_index_filename)
        bpath = os.path.join(self.config.store_dir, self.config.binary_index_filename)
        if os.path.exists(fpath):
            self.float_index = FloatIndex.load(fpath)
        if os.path.exists(bpath):
            self.binary_index = BinaryIndex.load(bpath)
        # Rewire the retriever to the freshly loaded indexes.
        self.retriever = Retriever(
            self.config, self.metadata, self.embedder,
            self.float_index, self.binary_index, self.compressor,
        )

    @classmethod
    def open(cls, store_dir: str) -> "HashMemoryEngine":
        cfg_path = os.path.join(store_dir, "config.json")
        if os.path.exists(cfg_path):
            with open(cfg_path) as fh:
                config = Config.from_json(fh.read())
            config.store_dir = store_dir
        else:
            config = Config(store_dir=store_dir)

        # Validate the storage-format manifest before trusting the data.
        from . import config as _cfg
        man_path = os.path.join(store_dir, "manifest.json")
        if os.path.exists(man_path):
            with open(man_path) as fh:
                manifest = json.load(fh)
            found = manifest.get("storage_format_version")
            if found != _cfg.STORAGE_FORMAT_VERSION:
                raise ValueError(
                    "Incompatible storage format: store was written with "
                    "storage_format_version=%r but this build expects %r. "
                    "Re-ingest or migrate the store." % (
                        found, _cfg.STORAGE_FORMAT_VERSION))

        engine = cls(config)
        engine.load()
        return engine

    def close(self) -> None:
        self.metadata.close()


def _merge_stats(acc: IngestStats, other: IngestStats) -> None:
    acc.documents += other.documents
    acc.chunks_seen += other.chunks_seen
    acc.unique_chunks += other.unique_chunks
    acc.duplicate_chunks += other.duplicate_chunks
    acc.raw_text_bytes += other.raw_text_bytes
    acc.compressed_text_bytes += other.compressed_text_bytes
