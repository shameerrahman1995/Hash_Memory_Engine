"""The retrieval layer: turn a text query into ranked :class:`RetrievalResult`s.

Three modes are supported (development plan, Phase 6):

* ``"float"`` — exact cosine search over the full-precision float index.
* ``"binary"`` — Hamming search over the compact binary index (fast, approximate;
  the score is ``-distance`` so that higher is still better).
* ``"binary_rerank"`` — binary shortlist, then exact float reranking.  This is
  the default and gives most of the accuracy of float at a fraction of the cost.

Whatever the mode, the returned integer rows are mapped back to their stored
:class:`~hme.types.ChunkRecord`s via the metadata store, their original text is
decompressed, and a :class:`RetrievalResult` is built for each hit.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np

from .types import RetrievalResult
from .reranking import FloatReranker


class Retriever:
    """Coordinates embedder, indexes and metadata to answer text queries."""

    def __init__(
        self,
        config,
        metadata,
        embedder,
        float_index,
        binary_index,
        compressor,
        rerank_store=None,
    ) -> None:
        self.config = config
        self.metadata = metadata
        self.embedder = embedder
        self.float_index = float_index
        self.binary_index = binary_index
        self.compressor = compressor
        self._reranker = FloatReranker(float_index)
        # Optional compact rerank backend (FP16/INT8/PQ store).  When None the
        # exact float reranker above is used — the historical behaviour.
        self.rerank_store = rerank_store

    # -- public API -------------------------------------------------------
    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        mode: Optional[str] = None,
        candidates: Optional[int] = None,
    ) -> List[RetrievalResult]:
        """Return up to ``top_k`` ranked results for ``query`` using ``mode``.

        ``candidates`` overrides the binary first-stage shortlist size for this
        call (used by the candidate-pool experiments); it defaults to
        ``config.first_stage_candidates``.
        """
        if top_k is None:
            top_k = self.config.top_k
        if mode is None:
            mode = self.config.default_mode
        if candidates is None:
            candidates = self.config.first_stage_candidates
        top_k = int(top_k)
        candidates = int(candidates)

        query_vec = np.asarray(
            self.embedder.embed_one(query), dtype=np.float32
        ).reshape(-1)

        if mode == "float":
            rows, scores = self.float_index.search(query_vec, top_k)
        elif mode == "binary":
            query_code = self._encode_binary(query_vec)
            rows, distances = self.binary_index.search(query_code, top_k)
            # Higher must mean better, so invert the Hamming distance.
            scores = -np.asarray(distances, dtype=np.float32)
        elif mode == "binary_rerank":
            query_code = self._encode_binary(query_vec)
            candidate_rows, _ = self.binary_index.search(query_code, candidates)
            rows, scores = self._rerank(query_vec, candidate_rows, top_k)
        else:
            raise ValueError("unknown retrieval mode: %r" % (mode,))

        return self._build_results(rows, scores)

    def _rerank(self, query_vec, candidate_rows, top_k):
        """Rerank a candidate shortlist via the compact store if present."""
        candidate_rows = np.asarray(candidate_rows, dtype=np.int64).reshape(-1)
        if self.rerank_store is None:
            return self._reranker.rerank(query_vec, candidate_rows, top_k)
        if candidate_rows.shape[0] == 0:
            return np.array([], dtype=np.int64), np.array([], dtype=np.float32)
        scores = np.asarray(
            self.rerank_store.score(query_vec, candidate_rows), dtype=np.float32
        )
        keep = min(top_k, candidate_rows.shape[0])
        order = np.argsort(-scores, kind="stable")[:keep]
        return candidate_rows[order], scores[order]

    # -- helpers ----------------------------------------------------------
    def _encode_binary(self, query_vec: np.ndarray) -> np.ndarray:
        """Produce the packed binary code for the query vector."""
        from .binary_codes import binarize_one

        return binarize_one(
            query_vec,
            self.config.binary_bits,
            method=self.config.binary_method,
        )

    def _build_results(
        self, rows: np.ndarray, scores: np.ndarray
    ) -> List[RetrievalResult]:
        rows = np.asarray(rows, dtype=np.int64).reshape(-1)
        scores = np.asarray(scores, dtype=np.float32).reshape(-1)
        if rows.shape[0] == 0:
            return []

        # Map row -> record so we stay aligned with ``scores`` even when some
        # rows have been deleted (garbage-collected) and no longer resolve — a
        # deleted row is simply dropped, never mismatched with another's score.
        int_rows = [int(r) for r in rows]
        fetched = self.metadata.get_chunks_by_rows(int_rows)
        by_row = {rec.vector_row: rec for rec in fetched if rec is not None}

        results: List[RetrievalResult] = []
        for r, score in zip(int_rows, scores):
            record = by_row.get(r)
            if record is None:
                continue
            text = self._get_text(record.chunk_id)
            results.append(
                RetrievalResult(
                    chunk_id=record.chunk_id,
                    text=text,
                    source=record.source,
                    title=record.title,
                    position=record.position,
                    score=float(score),
                    document_id=record.document_id,
                )
            )
        return results

    def _get_text(self, chunk_id: str) -> str:
        """Decompress the original text for a chunk id."""
        get_text = getattr(self.metadata, "get_text", None)
        if get_text is not None:
            return get_text(chunk_id, self.compressor)
        blob = self.metadata.get_blob(chunk_id)
        if blob is None:
            return ""
        return self.compressor.decompress(blob).decode("utf-8")
