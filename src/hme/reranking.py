"""Second-stage exact reranking for two-stage retrieval.

The binary index produces a cheap shortlist of candidate rows; the reranker then
fetches the *full-precision* float vectors for exactly those candidates and
re-scores them by cosine similarity.  This recovers most of the accuracy lost to
binary quantisation while only paying the float cost on the shortlist
(development plan, Phase 6).
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

from .indexing import FloatIndex


class FloatReranker:
    """Rerank binary-shortlisted candidates by exact float cosine similarity."""

    def __init__(self, float_index: FloatIndex) -> None:
        self.float_index = float_index

    def rerank(
        self,
        query_vec: np.ndarray,
        candidate_rows: np.ndarray,
        k: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return the top-``k`` (rows, cosine scores) among ``candidate_rows``.

        Vectors are assumed L2-normalised, so cosine == dot product.  Results are
        sorted by score descending.
        """
        candidate_rows = np.asarray(candidate_rows, dtype=np.int64).reshape(-1)
        query_vec = np.asarray(query_vec, dtype=np.float32).reshape(-1)

        if candidate_rows.shape[0] == 0:
            return (
                np.empty((0,), dtype=np.int64),
                np.empty((0,), dtype=np.float32),
            )

        vectors = self.float_index.vectors_for_rows(candidate_rows)
        scores = vectors @ query_vec

        k = int(min(max(k, 0), scores.shape[0]))
        if k == 0:
            return (
                np.empty((0,), dtype=np.int64),
                np.empty((0,), dtype=np.float32),
            )

        part = np.argpartition(-scores, k - 1)[:k]
        order = part[np.argsort(-scores[part], kind="stable")]
        return candidate_rows[order], scores[order].astype(np.float32)
