"""Tests for the float and binary vector indexes (SPEC Phase 6)."""
import numpy as np

from hme.indexing import FloatIndex, BinaryIndex
from hme.binary_codes import binarize, hamming_distance


def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def test_float_index_nearest_by_cosine_and_k():
    dim = 8
    idx = FloatIndex(dim)
    vecs = np.stack([
        _unit([1, 0, 0, 0, 0, 0, 0, 0]),   # row 10
        _unit([0, 1, 0, 0, 0, 0, 0, 0]),   # row 11
        _unit([0.9, 0.1, 0, 0, 0, 0, 0, 0]),  # row 12 - close to row 10
    ])
    rows = np.array([10, 11, 12], dtype=np.int64)
    idx.add(rows, vecs)

    query = _unit([1, 0, 0, 0, 0, 0, 0, 0])
    got_rows, scores = idx.search(query, k=1)
    assert got_rows.tolist() == [10]  # exact match is nearest

    # k=2 must return the two closest (rows 10 then 12), descending cosine.
    got_rows2, scores2 = idx.search(query, k=2)
    assert got_rows2.tolist() == [10, 12]
    assert scores2[0] >= scores2[1]
    assert scores2[0] > 0.99  # exact match cosine ~1.0

    # k is honoured / clamped to index size.
    assert idx.search(query, k=99)[0].shape[0] == 3


def test_binary_index_hamming_ordering():
    idx = BinaryIndex(nbytes=1)
    # Codes chosen so Hamming distances to the query are distinct.
    codes = np.array([
        [0b00000000],  # row 0
        [0b00000001],  # row 1 -> dist 1 from query 0b00000011
        [0b00000111],  # row 2 -> dist 1 from query
        [0b11111111],  # row 3 -> dist 6 from query
    ], dtype=np.uint8)
    rows = np.array([0, 1, 2, 3], dtype=np.int64)
    idx.add(rows, codes)

    query = np.array([0b00000011], dtype=np.uint8)
    got_rows, dists = idx.search(query, k=4)
    # Distances must be ascending.
    assert dists.tolist() == sorted(dists.tolist())
    # Nearest is row 1 or 2 (both dist 1), farthest must be row 3.
    assert got_rows.tolist()[-1] == 3
    assert dists.tolist()[-1] == 6

    # Cross-check against the raw hamming_distance helper.
    expected = hamming_distance(codes, query)
    assert expected.tolist() == [2, 1, 1, 6]


def test_float_index_save_load_round_trip(tmp_path):
    dim = 16
    rng = np.random.default_rng(0)
    vecs = rng.standard_normal((5, dim)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    rows = np.array([3, 7, 8, 20, 21], dtype=np.int64)

    idx = FloatIndex(dim)
    idx.add(rows, vecs)
    query = vecs[2]
    before_rows, before_scores = idx.search(query, k=3)

    path = str(tmp_path / "float.index.npz")
    idx.save(path)
    loaded = FloatIndex.load(path)
    after_rows, after_scores = loaded.search(query, k=3)

    assert loaded.size == idx.size
    assert after_rows.tolist() == before_rows.tolist()
    np.testing.assert_allclose(after_scores, before_scores, rtol=1e-6, atol=1e-6)


def test_binary_index_save_load_round_trip(tmp_path):
    rng = np.random.default_rng(1)
    vecs = rng.standard_normal((6, 32)).astype(np.float32)
    codes = binarize(vecs, bits=16)  # nbytes = 2
    rows = np.array([1, 2, 3, 4, 5, 6], dtype=np.int64)

    idx = BinaryIndex(nbytes=codes.shape[1])
    idx.add(rows, codes)
    query = codes[4]
    before_rows, before_dists = idx.search(query, k=4)

    path = str(tmp_path / "binary.index.npz")
    idx.save(path)
    loaded = BinaryIndex.load(path)
    after_rows, after_dists = loaded.search(query, k=4)

    assert loaded.size == idx.size
    assert after_rows.tolist() == before_rows.tolist()
    assert after_dists.tolist() == before_dists.tolist()
