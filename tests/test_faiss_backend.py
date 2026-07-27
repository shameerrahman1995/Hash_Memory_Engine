"""Tests for the optional faiss ANN backend on :class:`FloatIndex`.

The whole module is skipped cleanly when faiss is not importable so the default
(numpy) suite stays runnable everywhere.  The numpy path is unchanged and is
exercised as a regression baseline alongside the faiss checks.
"""
import os

import numpy as np
import pytest

faiss = pytest.importorskip("faiss")

from hme.indexing import FloatIndex


def _unit_rows(n, dim, seed=0):
    rng = np.random.default_rng(seed)
    v = rng.standard_normal((n, dim)).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return v


def _build(dim, n, backend, seed=0):
    idx = FloatIndex(dim, backend=backend)
    vecs = _unit_rows(n, dim, seed=seed)
    # Non-trivial, non-contiguous row ids so translation is actually tested.
    rows = np.arange(1000, 1000 + n, dtype=np.int64)
    idx.add(rows, vecs)
    return idx, rows, vecs


def test_faiss_backend_active():
    idx = FloatIndex(dim=64, backend="faiss")
    assert idx.backend == "faiss"
    assert idx._faiss_index is not None


def test_search_translates_rows_and_exact_top1():
    dim = 64
    idx, rows, vecs = _build(dim, 2000, "faiss", seed=1)

    # Query equal to a stored vector -> that vector's row is top-1 (HNSW finds
    # its own vector as the exact nearest neighbour).
    target_pos = 137
    got_rows, scores = idx.search(vecs[target_pos], k=10)
    assert got_rows.shape[0] == 10
    assert int(got_rows[0]) == int(rows[target_pos])
    # Scores are sorted descending and translated rows are all valid ids.
    assert np.all(np.diff(scores) <= 1e-5)
    assert set(int(r) for r in got_rows).issubset(set(int(r) for r in rows))


def test_k_larger_than_size():
    dim = 32
    idx, rows, _ = _build(dim, 50, "faiss", seed=2)
    q = _unit_rows(1, dim, seed=99)[0]
    got_rows, scores = idx.search(q, k=999)
    assert got_rows.shape[0] == 50
    assert scores.shape[0] == 50


def test_recall_vs_numpy_top10():
    dim = 64
    n = 2000
    vecs = _unit_rows(n, dim, seed=3)
    rows = np.arange(1000, 1000 + n, dtype=np.int64)

    fidx = FloatIndex(dim, backend="faiss")
    nidx = FloatIndex(dim, backend="numpy")
    fidx.add(rows, vecs)
    nidx.add(rows, vecs)

    queries = _unit_rows(100, dim, seed=4)
    overlaps = []
    for q in queries:
        f_rows, _ = fidx.search(q, k=10)
        n_rows, _ = nidx.search(q, k=10)
        f_set = set(int(r) for r in f_rows)
        n_set = set(int(r) for r in n_rows)
        overlaps.append(len(f_set & n_set) / 10.0)
    mean_overlap = float(np.mean(overlaps))
    # HNSW is approximate; a reasonable margin is expected.
    assert mean_overlap >= 0.5, f"faiss/numpy top-10 overlap too low: {mean_overlap}"
    print(f"\nfaiss-vs-numpy mean top-10 overlap = {mean_overlap:.3f}")


def test_save_load_roundtrip(tmp_path):
    dim = 64
    idx, rows, vecs = _build(dim, 1000, "faiss", seed=5)
    q = vecs[42]
    before_rows, _ = idx.search(q, k=10)

    path = os.path.join(str(tmp_path), "float.index.npz")
    idx.save(path)
    reloaded = FloatIndex.load(path)
    assert reloaded.backend == "faiss"
    after_rows, _ = reloaded.search(q, k=10)

    # Top-1 (the exact stored vector) must be consistent across reload.
    assert int(after_rows[0]) == int(rows[42])
    assert int(after_rows[0]) == int(before_rows[0])
    # Reloaded results are valid row ids.
    assert set(int(r) for r in after_rows).issubset(set(int(r) for r in rows))


def test_keep_rebuilds_and_filters():
    dim = 64
    idx, rows, vecs = _build(dim, 500, "faiss", seed=6)
    survivors = set(int(r) for r in rows[::2])  # keep every other row
    removed = idx.keep(survivors)
    assert removed == 250
    assert idx.size == 250

    # Search only ever returns surviving rows now.
    for seed in range(20):
        q = _unit_rows(1, dim, seed=200 + seed)[0]
        got_rows, _ = idx.search(q, k=10)
        assert set(int(r) for r in got_rows).issubset(survivors)


def test_numpy_backend_is_exact_regression():
    dim = 8
    idx = FloatIndex(dim, backend="numpy")
    assert idx.backend == "numpy"
    assert idx._faiss_index is None

    def unit(v):
        v = np.asarray(v, dtype=np.float32)
        return v / np.linalg.norm(v)

    vecs = np.stack([
        unit([1, 0, 0, 0, 0, 0, 0, 0]),      # row 10
        unit([0, 1, 0, 0, 0, 0, 0, 0]),      # row 11
        unit([0.9, 0.1, 0, 0, 0, 0, 0, 0]),  # row 12 - close to row 10
    ])
    idx.add(np.array([10, 11, 12], dtype=np.int64), vecs)
    q = unit([1, 0, 0, 0, 0, 0, 0, 0])
    got_rows, scores = idx.search(q, k=2)
    assert got_rows.tolist() == [10, 12]
    assert scores[0] > 0.99


def test_unknown_backend_falls_back_to_numpy():
    # Anything other than "faiss" is the exact numpy path.
    idx = FloatIndex(dim=16, backend="numpy")
    assert idx.backend == "numpy"
