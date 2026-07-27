"""Vector indexes for the Hash Memory Engine.

Two brute-force indexes back the retrieval layer:

* :class:`FloatIndex` holds L2-normalised float32 vectors and scores queries by
  cosine similarity (which, for unit vectors, is simply the dot product).
* :class:`BinaryIndex` holds packed uint8 binary codes and scores queries by
  Hamming distance.

Both keep a parallel array of integer ``rows`` — the ``vector_row`` ids that the
metadata store assigns to each chunk.  Search returns those ids (not positional
offsets), so the retrieval layer can map results straight back to
:class:`~hme.types.ChunkRecord` rows.

The implementation is intentionally pure NumPy: it is exact, dependency-free and
plenty fast for the MVP's target scale.  ``faiss`` is used opportunistically for
the float index *if* it happens to be importable, but the NumPy path is the
default and is always available.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

try:  # pragma: no cover - hamming lives in a sibling module
    from .binary_codes import hamming_distance as _hamming_distance
except Exception:  # pragma: no cover - fallback keeps BinaryIndex self-contained
    _hamming_distance = None


# Popcount lookup table used by the local Hamming fallback.  Only referenced if
# ``hme.binary_codes`` is not importable.
_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint16)


def _hamming(codes: np.ndarray, query_code: np.ndarray) -> np.ndarray:
    """Hamming distance from every row of ``codes`` to ``query_code``.

    Prefers the shared implementation in :mod:`hme.binary_codes`; falls back to
    a self-contained XOR + popcount so this module works in isolation.
    """
    if _hamming_distance is not None:
        return np.asarray(_hamming_distance(codes, query_code))
    xor = np.bitwise_xor(codes, query_code.reshape(1, -1))
    return _POPCOUNT[xor].sum(axis=1).astype(np.int64)


def _try_import_faiss():
    """Import faiss if available, else return ``None`` (lazy + guarded).

    Kept as a function so importing :mod:`hme` never hard-depends on faiss and
    the float index can silently degrade to the exact NumPy path.
    """
    try:  # pragma: no cover - import cover depends on the environment
        import faiss  # type: ignore

        return faiss
    except Exception:  # pragma: no cover - no faiss installed
        return None


# HNSW build/search parameters.  Chosen to match the Sprint-3 measurement
# (HNSW ~2ms vs numpy ~54ms at 1M) while keeping recall high.
_HNSW_M = 32
_HNSW_EF_CONSTRUCTION = 40
_HNSW_EF_SEARCH = 64


class FloatIndex:
    """Cosine-similarity index over L2-normalised float32 vectors.

    The exact NumPy brute-force path is always maintained (``_rows`` /
    ``_vectors``) so :meth:`vectors_for_rows`, :meth:`keep`, persistence and the
    float reranker keep working unchanged.  When ``backend="faiss"`` and faiss
    is importable, a faiss ``IndexHNSWFlat`` (inner-product metric) is kept *in
    addition* to give low-latency ANN search at scale.  If faiss is unavailable
    the index transparently falls back to ``backend="numpy"``.
    """

    def __init__(self, dim: int, backend: str = "numpy") -> None:
        self.dim = int(dim)
        self._rows = np.empty((0,), dtype=np.int64)
        self._vectors = np.empty((0, self.dim), dtype=np.float32)

        # Resolve the ANN backend.  "faiss" only sticks if faiss imports;
        # otherwise we silently degrade to the exact numpy path.
        self._faiss = None
        self._faiss_index = None
        # faiss internal position -> our vector_row id (parallel to add order).
        self._faiss_rowmap: list = []
        requested = (backend or "numpy").lower()
        if requested == "faiss":
            self._faiss = _try_import_faiss()
        self.backend = "faiss" if self._faiss is not None else "numpy"
        if self.backend == "faiss":
            self._new_faiss_index()

    # -- faiss helpers ----------------------------------------------------
    def _new_faiss_index(self):
        """Create a fresh (empty) faiss HNSW inner-product index."""
        faiss = self._faiss
        index = faiss.IndexHNSWFlat(self.dim, _HNSW_M, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = _HNSW_EF_CONSTRUCTION
        index.hnsw.efSearch = _HNSW_EF_SEARCH
        self._faiss_index = index
        self._faiss_rowmap = []

    def _rebuild_faiss(self) -> None:
        """Rebuild the faiss index from the current numpy vectors/rows.

        Used on load and after :meth:`keep`, since HNSW cannot delete in place.
        """
        if self._faiss is None:
            return
        self._new_faiss_index()
        if self._vectors.shape[0]:
            vecs = np.ascontiguousarray(self._vectors, dtype=np.float32)
            self._faiss_index.add(vecs)
            self._faiss_rowmap = [int(r) for r in self._rows.tolist()]

    # -- accessors --------------------------------------------------------
    @property
    def rows(self) -> np.ndarray:
        """The stored ``vector_row`` ids, in insertion order (read-only view)."""
        return self._rows

    @property
    def vectors(self) -> np.ndarray:
        """The stored float32 vectors, in insertion order (read-only view)."""
        return self._vectors

    # -- mutation ---------------------------------------------------------
    def add(self, rows: np.ndarray, vectors: np.ndarray) -> None:
        """Append ``vectors`` (assumed L2-normalised) with their row ids."""
        rows = np.asarray(rows, dtype=np.int64).reshape(-1)
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        if vectors.shape[0] != rows.shape[0]:
            raise ValueError("rows and vectors must have matching length")
        if vectors.shape[1] != self.dim:
            raise ValueError(
                "vector dim %d does not match index dim %d"
                % (vectors.shape[1], self.dim)
            )
        self._rows = np.concatenate([self._rows, rows])
        self._vectors = np.concatenate([self._vectors, vectors], axis=0)
        # Mirror the append into the faiss index, keeping the position->row map
        # aligned with faiss' contiguous internal ids.
        if self.backend == "faiss":
            self._faiss_index.add(np.ascontiguousarray(vectors, dtype=np.float32))
            self._faiss_rowmap.extend(int(r) for r in rows.tolist())

    def keep(self, keep_rows) -> int:
        """Drop every stored row whose id is not in ``keep_rows``.

        Used by ``HashMemoryEngine.compact()`` to physically reclaim the vectors
        of garbage-collected chunks.  Returns the number of rows removed."""
        keep_rows = set(int(r) for r in keep_rows)
        mask = np.array([int(r) in keep_rows for r in self._rows], dtype=bool)
        removed = int((~mask).sum())
        self._rows = self._rows[mask]
        self._vectors = self._vectors[mask]
        # HNSW cannot delete efficiently: rebuild from the surviving vectors.
        if self.backend == "faiss":
            self._rebuild_faiss()
        return removed

    # -- query ------------------------------------------------------------
    def search(self, query: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        """Return the ``k`` highest-cosine (rows, scores), sorted descending."""
        query = np.asarray(query, dtype=np.float32).reshape(-1)
        if self._vectors.shape[0] == 0:
            return (
                np.empty((0,), dtype=np.int64),
                np.empty((0,), dtype=np.float32),
            )
        if self.backend == "faiss":
            return self._search_faiss(query, k)
        # Unit vectors: cosine == dot product.
        scores = self._vectors @ query
        k = int(min(max(k, 0), scores.shape[0]))
        if k == 0:
            return (
                np.empty((0,), dtype=np.int64),
                np.empty((0,), dtype=np.float32),
            )
        # argpartition for the top-k, then sort that slice descending.
        part = np.argpartition(-scores, k - 1)[:k]
        order = part[np.argsort(-scores[part], kind="stable")]
        return self._rows[order], scores[order].astype(np.float32)

    def _search_faiss(
        self, query: np.ndarray, k: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """faiss (HNSW / inner-product) ANN search with the numpy contract.

        Returns (rows, scores) translated from faiss internal positions back to
        ``vector_row`` ids, sorted by score descending.  ``k`` is clamped to the
        index size.
        """
        n = len(self._faiss_rowmap)
        k = int(min(max(k, 0), n))
        if k == 0:
            return (
                np.empty((0,), dtype=np.int64),
                np.empty((0,), dtype=np.float32),
            )
        q = np.ascontiguousarray(query.reshape(1, -1), dtype=np.float32)
        scores, positions = self._faiss_index.search(q, k)
        scores = scores[0]
        positions = positions[0]
        # Drop faiss' -1 sentinels (returned when fewer than k are found) and
        # translate internal positions -> our vector_row ids via the rowmap.
        rowmap = self._faiss_rowmap
        out_rows = []
        out_scores = []
        for pos, sc in zip(positions, scores):
            if pos < 0 or pos >= n:
                continue
            out_rows.append(rowmap[pos])
            out_scores.append(sc)
        # faiss already returns results best-first for inner product, but sort
        # defensively so the descending contract always holds.
        order = np.argsort(-np.asarray(out_scores, dtype=np.float32), kind="stable")
        rows_arr = np.asarray(out_rows, dtype=np.int64)[order]
        scores_arr = np.asarray(out_scores, dtype=np.float32)[order]
        return rows_arr, scores_arr

    def vectors_for_rows(self, rows: np.ndarray) -> np.ndarray:
        """Return the stored vectors for ``rows`` in the requested order.

        Used by :class:`~hme.reranking.FloatReranker`.  Rows not present in the
        index are represented by a zero vector so the caller still gets a dense
        matrix aligned with the input order.
        """
        rows = np.asarray(rows, dtype=np.int64).reshape(-1)
        # Map row id -> position in the stored arrays.
        lookup = {int(r): i for i, r in enumerate(self._rows)}
        out = np.zeros((rows.shape[0], self.dim), dtype=np.float32)
        for i, r in enumerate(rows):
            pos = lookup.get(int(r))
            if pos is not None:
                out[i] = self._vectors[pos]
        return out

    # -- persistence ------------------------------------------------------
    def save(self, path: str) -> None:
        # Only the numpy arrays are persisted; the faiss index is rebuilt from
        # them on load (simple + robust).  The requested backend name is stored
        # as a string array so load() can restore it.
        np.savez(
            path,
            dim=np.int64(self.dim),
            rows=self._rows,
            vectors=self._vectors,
            backend=np.array(self.backend),
        )

    @classmethod
    def load(cls, path: str) -> "FloatIndex":
        with np.load(path, allow_pickle=False) as data:
            backend = str(data["backend"]) if "backend" in data.files else "numpy"
            index = cls(int(data["dim"]), backend=backend)
            index._rows = data["rows"].astype(np.int64)
            index._vectors = data["vectors"].astype(np.float32)
        # Rebuild the faiss index from the loaded vectors when faiss is active.
        if index.backend == "faiss":
            index._rebuild_faiss()
        return index

    # -- introspection ----------------------------------------------------
    @property
    def size(self) -> int:
        return int(self._rows.shape[0])


class BinaryIndex:
    """Brute-force Hamming-distance index over packed uint8 binary codes."""

    def __init__(self, nbytes: int) -> None:
        self.nbytes = int(nbytes)
        self._rows = np.empty((0,), dtype=np.int64)
        self._codes = np.empty((0, self.nbytes), dtype=np.uint8)

    @property
    def rows(self) -> np.ndarray:
        """The stored ``vector_row`` ids, in insertion order (read-only view)."""
        return self._rows

    # -- mutation ---------------------------------------------------------
    def add(self, rows: np.ndarray, codes: np.ndarray) -> None:
        """Append packed ``codes`` with their row ids."""
        rows = np.asarray(rows, dtype=np.int64).reshape(-1)
        codes = np.asarray(codes, dtype=np.uint8)
        if codes.ndim == 1:
            codes = codes.reshape(1, -1)
        if codes.shape[0] != rows.shape[0]:
            raise ValueError("rows and codes must have matching length")
        if codes.shape[1] != self.nbytes:
            raise ValueError(
                "code width %d does not match index width %d"
                % (codes.shape[1], self.nbytes)
            )
        self._rows = np.concatenate([self._rows, rows])
        self._codes = np.concatenate([self._codes, codes], axis=0)

    def keep(self, keep_rows) -> int:
        """Drop every stored row whose id is not in ``keep_rows`` (compaction)."""
        keep_rows = set(int(r) for r in keep_rows)
        mask = np.array([int(r) in keep_rows for r in self._rows], dtype=bool)
        removed = int((~mask).sum())
        self._rows = self._rows[mask]
        self._codes = self._codes[mask]
        return removed

    # -- query ------------------------------------------------------------
    def search(
        self, query_code: np.ndarray, k: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return the ``k`` lowest-Hamming (rows, distances), sorted ascending."""
        query_code = np.asarray(query_code, dtype=np.uint8).reshape(-1)
        if self._codes.shape[0] == 0:
            return (
                np.empty((0,), dtype=np.int64),
                np.empty((0,), dtype=np.int64),
            )
        distances = _hamming(self._codes, query_code)
        k = int(min(max(k, 0), distances.shape[0]))
        if k == 0:
            return (
                np.empty((0,), dtype=np.int64),
                np.empty((0,), dtype=np.int64),
            )
        part = np.argpartition(distances, k - 1)[:k]
        order = part[np.argsort(distances[part], kind="stable")]
        return self._rows[order], distances[order].astype(np.int64)

    # -- persistence ------------------------------------------------------
    def save(self, path: str) -> None:
        np.savez(
            path,
            nbytes=np.int64(self.nbytes),
            rows=self._rows,
            codes=self._codes,
        )

    @classmethod
    def load(cls, path: str) -> "BinaryIndex":
        with np.load(path, allow_pickle=False) as data:
            index = cls(int(data["nbytes"]))
            index._rows = data["rows"].astype(np.int64)
            index._codes = data["codes"].astype(np.uint8)
        return index

    # -- introspection ----------------------------------------------------
    @property
    def size(self) -> int:
        return int(self._rows.shape[0])
