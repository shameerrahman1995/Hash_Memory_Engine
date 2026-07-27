"""Quantised rerank stores for the Hash Memory Engine.

The binary index produces a cheap shortlist; a *rerank store* re-scores exactly
those candidates against the full-precision query.  The float32 store recovers
the most accuracy but is the most expensive to keep in RAM/on disk.  This module
provides a family of quantised alternatives that trade a little ranking accuracy
for a large reduction in storage:

* :class:`FloatRerankStore`  — reference float32 store (exact dot product).
* :class:`FP16RerankStore`   — float16 payloads, dequantised for scoring.
* :class:`Int8RerankStore`   — per-vector symmetric int8 quantisation.
* :class:`PQRerankStore`     — product quantisation with asymmetric distance
  computation (ADC) using a small deterministic NumPy k-means.

All stores share the :class:`RerankStore` interface.  Vectors are assumed to be
L2-normalised float32 embeddings, so the dot product equals cosine similarity.
``rows`` are the engine's ``vector_row`` ids; :meth:`RerankStore.score` receives
a subset of those ids (the binary shortlist) and returns one score per candidate
aligned to ``candidate_rows`` order, with unknown rows mapped to ``-inf``.

The implementation is pure NumPy + stdlib: no sklearn, no torch.
"""
from __future__ import annotations

from typing import Dict

import numpy as np

_NEG_INF = np.float32(-np.inf)


class RerankStore:
    """Base class for all rerank stores.

    Subclasses persist their vector payloads in whatever quantised form they
    prefer, but they all expose the same query-time interface and the same
    storage-accounting helpers.
    """

    #: One of ``"float32" | "float16" | "int8" | "pq"``.  Set by each subclass.
    kind: str = ""

    def __init__(self, dim: int) -> None:
        self.dim = int(dim)
        self._rows = np.empty((0,), dtype=np.int64)
        # row id -> storage index, rebuilt in :meth:`build` / :meth:`load`.
        self._row_to_idx: Dict[int, int] = {}

    # -- introspection ----------------------------------------------------
    @property
    def size(self) -> int:
        """Number of stored vectors."""
        return int(self._rows.shape[0])

    # -- helpers ----------------------------------------------------------
    def _index_build(self, rows: np.ndarray) -> np.ndarray:
        """Normalise ``rows`` and (re)build the row-id -> storage-index map."""
        rows = np.asarray(rows, dtype=np.int64).reshape(-1)
        self._rows = rows
        self._row_to_idx = {int(r): i for i, r in enumerate(rows)}
        return rows

    @staticmethod
    def _prep_vectors(vectors: np.ndarray, dim: int) -> np.ndarray:
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        if vectors.shape[1] != dim:
            raise ValueError(
                "vector dim %d does not match store dim %d"
                % (vectors.shape[1], dim)
            )
        return vectors

    def _resolve_indices(self, candidate_rows: np.ndarray):
        """Map ``candidate_rows`` to storage indices.

        Returns ``(candidate_rows, indices, known_mask)`` where ``indices`` holds
        the storage index for known rows (0 for unknown, masked out by
        ``known_mask``).
        """
        candidate_rows = np.asarray(candidate_rows, dtype=np.int64).reshape(-1)
        indices = np.empty(candidate_rows.shape[0], dtype=np.int64)
        known = np.zeros(candidate_rows.shape[0], dtype=bool)
        for i, r in enumerate(candidate_rows):
            pos = self._row_to_idx.get(int(r))
            if pos is not None:
                indices[i] = pos
                known[i] = True
            else:
                indices[i] = 0
        return candidate_rows, indices, known

    # -- interface --------------------------------------------------------
    def build(self, rows: np.ndarray, vectors: np.ndarray) -> None:
        raise NotImplementedError

    def score(self, query: np.ndarray, candidate_rows: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def nbytes(self) -> int:
        """Total bytes the vector payload (incl. codebooks/scales) occupies."""
        raise NotImplementedError

    def _fixed_overhead(self) -> int:
        """Bytes of fixed (size-independent) overhead — codebook for PQ, else 0."""
        return 0

    def per_vector_bytes(self) -> float:
        """``(nbytes - fixed_overhead) / size`` — for scaling estimates."""
        if self.size == 0:
            return 0.0
        return (self.nbytes() - self._fixed_overhead()) / self.size

    def save(self, path: str) -> None:
        raise NotImplementedError

    # -- persistence dispatch --------------------------------------------
    @classmethod
    def load(cls, path: str) -> "RerankStore":
        """Load a store, dispatching to the correct subclass on stored ``kind``."""
        with np.load(path, allow_pickle=False) as data:
            kind = str(data["kind"])
            payload = {key: data[key] for key in data.files}
        registry = {
            "float32": FloatRerankStore,
            "float16": FP16RerankStore,
            "int8": Int8RerankStore,
            "pq": PQRerankStore,
        }
        target = registry.get(kind)
        if target is None:
            raise ValueError("unknown rerank store kind %r" % kind)
        return target._from_payload(payload)

    @classmethod
    def _from_payload(cls, payload: Dict[str, np.ndarray]) -> "RerankStore":
        raise NotImplementedError


class FloatRerankStore(RerankStore):
    """Reference store: exact float32 dot product (== cosine for unit vectors)."""

    kind = "float32"

    def __init__(self, dim: int) -> None:
        super().__init__(dim)
        self._vectors = np.empty((0, self.dim), dtype=np.float32)

    def build(self, rows: np.ndarray, vectors: np.ndarray) -> None:
        rows = self._index_build(rows)
        vectors = self._prep_vectors(vectors, self.dim)
        if vectors.shape[0] != rows.shape[0]:
            raise ValueError("rows and vectors must have matching length")
        self._vectors = vectors

    def score(self, query: np.ndarray, candidate_rows: np.ndarray) -> np.ndarray:
        query = np.asarray(query, dtype=np.float32).reshape(-1)
        candidate_rows, indices, known = self._resolve_indices(candidate_rows)
        out = np.full(candidate_rows.shape[0], _NEG_INF, dtype=np.float32)
        if known.any():
            sub = self._vectors[indices[known]] @ query
            out[known] = sub.astype(np.float32)
        return out

    def nbytes(self) -> int:
        return int(self.size * self.dim * 4)

    def save(self, path: str) -> None:
        np.savez(
            path,
            kind=self.kind,
            dim=np.int64(self.dim),
            rows=self._rows,
            vectors=self._vectors,
        )

    @classmethod
    def _from_payload(cls, payload: Dict[str, np.ndarray]) -> "FloatRerankStore":
        store = cls(int(payload["dim"]))
        store._index_build(payload["rows"])
        store._vectors = payload["vectors"].astype(np.float32)
        return store


class FP16RerankStore(RerankStore):
    """Store payloads as float16; dequantise to float32 for scoring."""

    kind = "float16"

    def __init__(self, dim: int) -> None:
        super().__init__(dim)
        self._vectors = np.empty((0, self.dim), dtype=np.float16)

    def build(self, rows: np.ndarray, vectors: np.ndarray) -> None:
        rows = self._index_build(rows)
        vectors = self._prep_vectors(vectors, self.dim)
        if vectors.shape[0] != rows.shape[0]:
            raise ValueError("rows and vectors must have matching length")
        self._vectors = vectors.astype(np.float16)

    def score(self, query: np.ndarray, candidate_rows: np.ndarray) -> np.ndarray:
        query = np.asarray(query, dtype=np.float32).reshape(-1)
        candidate_rows, indices, known = self._resolve_indices(candidate_rows)
        out = np.full(candidate_rows.shape[0], _NEG_INF, dtype=np.float32)
        if known.any():
            sub = self._vectors[indices[known]].astype(np.float32) @ query
            out[known] = sub.astype(np.float32)
        return out

    def nbytes(self) -> int:
        return int(self.size * self.dim * 2)

    def save(self, path: str) -> None:
        np.savez(
            path,
            kind=self.kind,
            dim=np.int64(self.dim),
            rows=self._rows,
            vectors=self._vectors,
        )

    @classmethod
    def _from_payload(cls, payload: Dict[str, np.ndarray]) -> "FP16RerankStore":
        store = cls(int(payload["dim"]))
        store._index_build(payload["rows"])
        store._vectors = payload["vectors"].astype(np.float16)
        return store


class Int8RerankStore(RerankStore):
    """Per-vector symmetric int8 quantisation.

    Each vector ``v`` gets its own scale ``s = max(|v|) / 127`` (zero-guarded).
    Codes are ``round(v / s)`` clipped to ``[-127, 127]`` and stored as ``int8``;
    reconstruction is ``code * s``.  For a query ``q`` the score of a candidate is
    ``(code.astype(f32) @ q) * s`` — equivalent to ``dot(reconstruct(v), q)``.
    """

    kind = "int8"

    def __init__(self, dim: int) -> None:
        super().__init__(dim)
        self._codes = np.empty((0, self.dim), dtype=np.int8)
        self._scales = np.empty((0,), dtype=np.float32)

    def build(self, rows: np.ndarray, vectors: np.ndarray) -> None:
        rows = self._index_build(rows)
        vectors = self._prep_vectors(vectors, self.dim)
        if vectors.shape[0] != rows.shape[0]:
            raise ValueError("rows and vectors must have matching length")
        max_abs = np.max(np.abs(vectors), axis=1)
        scales = max_abs / 127.0
        # Zero-guard: a fully-zero vector reconstructs to zero regardless.
        scales = np.where(scales > 0.0, scales, 1.0).astype(np.float32)
        codes = np.round(vectors / scales[:, None])
        codes = np.clip(codes, -127, 127).astype(np.int8)
        self._codes = codes
        self._scales = scales

    def score(self, query: np.ndarray, candidate_rows: np.ndarray) -> np.ndarray:
        query = np.asarray(query, dtype=np.float32).reshape(-1)
        candidate_rows, indices, known = self._resolve_indices(candidate_rows)
        out = np.full(candidate_rows.shape[0], _NEG_INF, dtype=np.float32)
        if known.any():
            sel = indices[known]
            raw = self._codes[sel].astype(np.float32) @ query
            out[known] = (raw * self._scales[sel]).astype(np.float32)
        return out

    def nbytes(self) -> int:
        return int(self.size * self.dim + self.size * 4)

    def save(self, path: str) -> None:
        np.savez(
            path,
            kind=self.kind,
            dim=np.int64(self.dim),
            rows=self._rows,
            codes=self._codes,
            scales=self._scales,
        )

    @classmethod
    def _from_payload(cls, payload: Dict[str, np.ndarray]) -> "Int8RerankStore":
        store = cls(int(payload["dim"]))
        store._index_build(payload["rows"])
        store._codes = payload["codes"].astype(np.int8)
        store._scales = payload["scales"].astype(np.float32)
        return store


def _kmeans(
    data: np.ndarray, k: int, iters: int, rng: np.random.Generator
) -> np.ndarray:
    """A tiny deterministic Lloyd's k-means.

    ``data`` is ``(n, d)`` float32.  Returns ``k`` centroids ``(k, d)``.  Initial
    centroids are sampled without replacement from ``data`` (with-replacement if
    ``n < k``).  Empty clusters are reseeded to a random data point each
    iteration.  Determinism comes entirely from the supplied ``rng``.
    """
    n = data.shape[0]
    if n == 0:
        return np.zeros((k, data.shape[1]), dtype=np.float32)
    replace = n < k
    init = rng.choice(n, size=k, replace=replace)
    centroids = data[init].astype(np.float32).copy()

    for _ in range(iters):
        # Assign: squared-distance argmin via the ||a-b||^2 expansion.
        dots = data @ centroids.T
        c_sq = np.sum(centroids * centroids, axis=1)
        dists = c_sq[None, :] - 2.0 * dots  # ||data||^2 dropped (constant per row)
        assign = np.argmin(dists, axis=1)

        new_centroids = centroids.copy()
        for j in range(k):
            members = data[assign == j]
            if members.shape[0] > 0:
                new_centroids[j] = members.mean(axis=0)
            else:
                # Empty cluster: reseed to a random data point.
                new_centroids[j] = data[rng.integers(0, n)]
        centroids = new_centroids.astype(np.float32)
    return centroids


class PQRerankStore(RerankStore):
    """Product quantisation with asymmetric distance computation (ADC).

    The ``dim``-dimensional space is split into ``m`` contiguous subspaces of
    width ``dsub = dim / m``.  A separate ``k``-entry codebook is trained per
    subspace with a small deterministic NumPy k-means.  Each vector is encoded to
    ``m`` uint8 codes (nearest centroid per subspace).

    At query time we precompute an ``(m, k)`` table where ``table[j, c]`` is the
    dot product of the query's ``j``-th sub-vector with centroid ``c`` of subspace
    ``j``.  A candidate's approximate dot product is ``sum_j table[j, code_j]``.
    """

    kind = "pq"

    def __init__(
        self,
        dim: int,
        m: int = 48,
        k: int = 256,
        iters: int = 12,
        seed: int = 0,
    ) -> None:
        super().__init__(dim)
        self.m = int(m)
        self.k = int(k)
        self.iters = int(iters)
        self.seed = int(seed)
        if self.dim % self.m != 0:
            raise ValueError(
                "PQ requires dim (%d) to be divisible by m (%d); "
                "got remainder %d" % (self.dim, self.m, self.dim % self.m)
            )
        self.dsub = self.dim // self.m
        self._codes = np.empty((0, self.m), dtype=np.uint8)
        # (m, k, dsub) codebooks.
        self._codebooks = np.zeros((self.m, self.k, self.dsub), dtype=np.float32)

    def build(self, rows: np.ndarray, vectors: np.ndarray) -> None:
        rows = self._index_build(rows)
        vectors = self._prep_vectors(vectors, self.dim)
        if vectors.shape[0] != rows.shape[0]:
            raise ValueError("rows and vectors must have matching length")
        n = vectors.shape[0]

        rng = np.random.default_rng(self.seed)
        codebooks = np.zeros((self.m, self.k, self.dsub), dtype=np.float32)
        codes = np.zeros((n, self.m), dtype=np.uint8)

        for j in range(self.m):
            sub = vectors[:, j * self.dsub : (j + 1) * self.dsub]
            centroids = _kmeans(sub, self.k, self.iters, rng)
            codebooks[j] = centroids
            # Assign each sub-vector to its nearest centroid.
            dots = sub @ centroids.T
            c_sq = np.sum(centroids * centroids, axis=1)
            dists = c_sq[None, :] - 2.0 * dots
            codes[:, j] = np.argmin(dists, axis=1).astype(np.uint8)

        self._codebooks = codebooks
        self._codes = codes

    def score(self, query: np.ndarray, candidate_rows: np.ndarray) -> np.ndarray:
        query = np.asarray(query, dtype=np.float32).reshape(-1)
        candidate_rows, indices, known = self._resolve_indices(candidate_rows)
        out = np.full(candidate_rows.shape[0], _NEG_INF, dtype=np.float32)
        if not known.any():
            return out

        # Precompute the ADC lookup table: table[j, c] = q_j . centroid_{j,c}.
        table = np.empty((self.m, self.k), dtype=np.float32)
        for j in range(self.m):
            q_sub = query[j * self.dsub : (j + 1) * self.dsub]
            table[j] = self._codebooks[j] @ q_sub

        sel = indices[known]
        cand_codes = self._codes[sel]  # (nk, m)
        col = np.arange(self.m)
        # table[col, cand_codes] gathers per-subspace dots, then sum over m.
        summed = table[col[None, :], cand_codes].sum(axis=1)
        out[known] = summed.astype(np.float32)
        return out

    def nbytes(self) -> int:
        codes = self.size * self.m
        codebook = self.m * self.k * self.dsub * 4
        return int(codes + codebook)

    def _fixed_overhead(self) -> int:
        return int(self.m * self.k * self.dsub * 4)

    def save(self, path: str) -> None:
        np.savez(
            path,
            kind=self.kind,
            dim=np.int64(self.dim),
            m=np.int64(self.m),
            k=np.int64(self.k),
            iters=np.int64(self.iters),
            seed=np.int64(self.seed),
            rows=self._rows,
            codes=self._codes,
            codebooks=self._codebooks,
        )

    @classmethod
    def _from_payload(cls, payload: Dict[str, np.ndarray]) -> "PQRerankStore":
        store = cls(
            int(payload["dim"]),
            m=int(payload["m"]),
            k=int(payload["k"]),
            iters=int(payload["iters"]),
            seed=int(payload["seed"]),
        )
        store._index_build(payload["rows"])
        store._codes = payload["codes"].astype(np.uint8)
        store._codebooks = payload["codebooks"].astype(np.float32)
        return store


def make_rerank_store(kind: str, dim: int, **kwargs) -> RerankStore:
    """Construct a rerank store by ``kind``.

    ``kind`` is one of ``"float32" | "float16" | "int8" | "pq"``.  For ``"pq"``
    the ``m``, ``k``, ``iters`` and ``seed`` keyword arguments are forwarded to
    :class:`PQRerankStore`; the other stores take no extra keyword arguments.
    """
    kind = str(kind).lower()
    if kind == "float32":
        return FloatRerankStore(dim, **kwargs)
    if kind == "float16":
        return FP16RerankStore(dim, **kwargs)
    if kind == "int8":
        return Int8RerankStore(dim, **kwargs)
    if kind == "pq":
        return PQRerankStore(dim, **kwargs)
    raise ValueError(
        "unknown rerank store kind %r (expected float32|float16|int8|pq)" % kind
    )
