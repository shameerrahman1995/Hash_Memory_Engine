"""Binary semantic codes for the Hash Memory Engine.

Float vectors are turned into compact packed-bit codes (uint8) so that a first
retrieval stage can score candidates with cheap Hamming distance before an
optional float rerank.

* ``"sign"``: if ``bits`` equals the vector dimensionality, threshold each
  component at zero (``>= 0`` -> 1).  Otherwise a fixed (seeded) Gaussian random
  projection maps to ``bits`` dimensions and the sign is taken.
* ``"random-projection"``: always uses a seeded Gaussian projection to ``bits``
  dimensions, then sign.

Codes are packed with :func:`numpy.packbits` (shape ``(n, bits // 8)``).
Hamming distance uses XOR plus a 256-entry uint8 popcount lookup table.
"""
from __future__ import annotations

import numpy as np

# 256-entry popcount lookup table, built once at import time.
_POPCOUNT = np.array(
    [bin(i).count("1") for i in range(256)], dtype=np.uint8
)


def _project(vectors: np.ndarray, bits: int, seed: int) -> np.ndarray:
    """Seeded Gaussian random projection of ``vectors`` to ``bits`` dims."""
    dim = vectors.shape[1]
    rng = np.random.default_rng(seed)
    projection = rng.standard_normal((dim, bits)).astype(np.float32)
    return vectors @ projection


def _bits_from_vectors(
    vectors: np.ndarray, bits: int, method: str, seed: int
) -> np.ndarray:
    """Return an ``(n, bits)`` uint8 array of 0/1 bits."""
    if bits % 8 != 0:
        raise ValueError("bits must be a multiple of 8")

    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2:
        raise ValueError("vectors must be a 2D array of shape (n, dim)")

    if method == "sign":
        if bits == vectors.shape[1]:
            projected = vectors
        else:
            projected = _project(vectors, bits, seed)
    elif method == "random-projection":
        projected = _project(vectors, bits, seed)
    else:
        raise ValueError(
            "Unknown method {!r}; expected 'sign' or 'random-projection'.".format(
                method
            )
        )

    return (projected >= 0).astype(np.uint8)


def binarize(
    vectors: np.ndarray, bits: int, method: str = "sign", seed: int = 0
) -> np.ndarray:
    """Binarise ``vectors`` into packed uint8 codes of shape ``(n, bits // 8)``."""
    bit_array = _bits_from_vectors(vectors, bits, method, seed)
    return np.packbits(bit_array, axis=1)


def binarize_one(
    vector: np.ndarray, bits: int, method: str = "sign", seed: int = 0
) -> np.ndarray:
    """Binarise a single ``(dim,)`` vector into a ``(bits // 8,)`` packed code."""
    vector = np.asarray(vector, dtype=np.float32).reshape(1, -1)
    return binarize(vector, bits, method=method, seed=seed)[0]


def hamming_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamming distance between each row of ``a`` and the single code ``b``.

    ``a`` is ``(n, nbytes)`` uint8, ``b`` is ``(nbytes,)`` uint8; returns
    ``(n,)`` integer distances via XOR followed by table-driven popcount.
    """
    a = np.asarray(a, dtype=np.uint8)
    b = np.asarray(b, dtype=np.uint8)
    if a.ndim == 1:
        a = a.reshape(1, -1)
    xored = np.bitwise_xor(a, b)
    # numpy >= 2.0 has a vectorised hardware popcount that is far faster at scale
    # than a table gather (it avoids allocating an (n, nbytes) index array).
    _bitcount = getattr(np, "bitwise_count", None)
    if _bitcount is not None:
        return _bitcount(xored).sum(axis=1).astype(np.int64)
    return _POPCOUNT[xored].sum(axis=1).astype(np.int64)
