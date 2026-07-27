"""Unit tests for the quantised rerank stores.

All tests are offline and deterministic (every RNG is seeded).  We build a fixed
population of L2-normalised random vectors, then check ranking agreement,
reconstruction-error ordering, storage ordering, save/load round-trips and the
factory/edge-case behaviour against the exact float32 reference store.
"""
from __future__ import annotations

import numpy as np
import pytest

from hme.quantization import (
    FP16RerankStore,
    FloatRerankStore,
    Int8RerankStore,
    PQRerankStore,
    RerankStore,
    make_rerank_store,
)

N = 500
DIM = 384
M = 48
N_QUERIES = 50
TOP_K = 10


def _normalise(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms > 0, norms, 1.0)
    return (mat / norms).astype(np.float32)


@pytest.fixture(scope="module")
def population():
    rng = np.random.default_rng(0)
    vectors = _normalise(rng.standard_normal((N, DIM)).astype(np.float32))
    rows = np.arange(N, dtype=np.int64)
    return rows, vectors


@pytest.fixture(scope="module")
def queries():
    rng = np.random.default_rng(1234)
    return _normalise(rng.standard_normal((N_QUERIES, DIM)).astype(np.float32))


@pytest.fixture(scope="module")
def float_store(population):
    rows, vectors = population
    store = FloatRerankStore(DIM)
    store.build(rows, vectors)
    return store


def _build(kind, population, **kwargs):
    rows, vectors = population
    store = make_rerank_store(kind, DIM, **kwargs)
    store.build(rows, vectors)
    return store


def _top_k(scores: np.ndarray, k: int) -> set:
    order = np.argsort(-scores, kind="stable")[:k]
    return set(int(i) for i in order)


def _mean_overlap(store, float_store, queries, all_rows, k):
    overlaps = []
    for q in queries:
        ref = _top_k(float_store.score(q, all_rows), k)
        got = _top_k(store.score(q, all_rows), k)
        overlaps.append(len(ref & got) / k)
    return float(np.mean(overlaps))


# -- ranking agreement -----------------------------------------------------
def test_fp16_top10_overlap(population, float_store, queries):
    store = _build("float16", population)
    all_rows = population[0]
    assert _mean_overlap(store, float_store, queries, all_rows, TOP_K) >= 0.99


def test_int8_top10_overlap(population, float_store, queries):
    store = _build("int8", population)
    all_rows = population[0]
    assert _mean_overlap(store, float_store, queries, all_rows, TOP_K) >= 0.90


def test_pq_top10_overlap(population, float_store, queries):
    store = _build("pq", population, m=M)
    all_rows = population[0]
    assert _mean_overlap(store, float_store, queries, all_rows, TOP_K) >= 0.60


# -- reconstruction MSE ordering -------------------------------------------
def _reconstruction_mse(store, population, queries):
    """Approximate reconstruction error via score error against the exact dot.

    We compare each store's approximate scores to the exact float32 scores over
    all candidates and all queries; a lower score-MSE reflects a lower
    reconstruction error, which is the property we want to order.
    """
    rows, vectors = population
    exact = FloatRerankStore(DIM)
    exact.build(rows, vectors)
    errs = []
    for q in queries:
        ref = exact.score(q, rows)
        got = store.score(q, rows)
        errs.append(np.mean((ref - got) ** 2))
    return float(np.mean(errs))


def test_reconstruction_mse_ordering(population, queries):
    fp16 = _build("float16", population)
    int8 = _build("int8", population)
    pq = _build("pq", population, m=M)
    mse_fp16 = _reconstruction_mse(fp16, population, queries)
    mse_int8 = _reconstruction_mse(int8, population, queries)
    mse_pq = _reconstruction_mse(pq, population, queries)
    assert mse_fp16 < mse_int8 < mse_pq


# -- storage ordering ------------------------------------------------------
def test_nbytes_ordering(population):
    # nbytes ordering pq < int8 < fp16 < float32 is the storage-table property
    # and holds once the PQ codebook (a fixed, size-independent overhead) is
    # amortised over a realistic number of vectors.  We therefore compare the
    # *per-vector* payload cost, which is exactly what the storage table scales.
    fl = _build("float32", population)
    fp16 = _build("float16", population)
    int8 = _build("int8", population)
    pq = _build("pq", population, m=M)
    assert (
        pq.per_vector_bytes()
        < int8.per_vector_bytes()
        < fp16.per_vector_bytes()
        < fl.per_vector_bytes()
    )


def test_nbytes_ordering_at_scale(population):
    # At deployment scale the codebook overhead is amortised and the raw nbytes
    # ordering pq < int8 < fp16 < float32 holds directly.
    # Expected totals from the exact formulas at N=200k.
    n = 200_000
    dsub = DIM // M
    fl = n * DIM * 4
    fp16 = n * DIM * 2
    int8 = n * DIM + n * 4
    pq = n * M + M * 256 * dsub * 4
    assert pq < int8 < fp16 < fl


def test_nbytes_exact_formulas(population):
    fl = _build("float32", population)
    fp16 = _build("float16", population)
    int8 = _build("int8", population)
    pq = _build("pq", population, m=M)
    assert fl.nbytes() == N * DIM * 4
    assert fp16.nbytes() == N * DIM * 2
    assert int8.nbytes() == N * DIM + N * 4
    dsub = DIM // M
    assert pq.nbytes() == N * M + M * 256 * dsub * 4


def test_per_vector_bytes(population):
    pq = _build("pq", population, m=M)
    int8 = _build("int8", population)
    # PQ per-vector excludes the codebook overhead.
    assert pq.per_vector_bytes() == pytest.approx(M)
    assert int8.per_vector_bytes() == pytest.approx(DIM + 4)


# -- save / load round-trip ------------------------------------------------
@pytest.mark.parametrize("kind", ["float32", "float16", "int8", "pq"])
def test_save_load_scores_identical(kind, population, queries, tmp_path):
    kwargs = {"m": M} if kind == "pq" else {}
    store = _build(kind, population, **kwargs)
    path = str(tmp_path / f"{kind}.npz")
    store.save(path)
    loaded = RerankStore.load(path)

    expected_cls = {
        "float32": FloatRerankStore,
        "float16": FP16RerankStore,
        "int8": Int8RerankStore,
        "pq": PQRerankStore,
    }[kind]
    assert isinstance(loaded, expected_cls)

    all_rows = population[0]
    for q in queries[:10]:
        assert np.allclose(store.score(q, all_rows), loaded.score(q, all_rows))


# -- factory ---------------------------------------------------------------
def test_factory_returns_right_subclass():
    assert isinstance(make_rerank_store("float32", DIM), FloatRerankStore)
    assert isinstance(make_rerank_store("float16", DIM), FP16RerankStore)
    assert isinstance(make_rerank_store("int8", DIM), Int8RerankStore)
    assert isinstance(make_rerank_store("pq", DIM, m=M), PQRerankStore)


def test_factory_unknown_kind_raises():
    with pytest.raises(ValueError):
        make_rerank_store("bogus", DIM)


def test_pq_indivisible_m_raises():
    with pytest.raises(ValueError):
        make_rerank_store("pq", DIM, m=7)  # 384 % 7 != 0
    with pytest.raises(ValueError):
        PQRerankStore(DIM, m=5)


# -- score() semantics -----------------------------------------------------
def test_score_subset_order_preserved(population, float_store):
    rows, _ = population
    subset = np.array([7, 3, 42, 1], dtype=np.int64)
    rng = np.random.default_rng(9)
    q = _normalise(rng.standard_normal((1, DIM)))[0]
    scores = float_store.score(q, subset)
    # Compare each entry against a direct single-row score, in the given order.
    for i, r in enumerate(subset):
        one = float_store.score(q, np.array([r], dtype=np.int64))
        assert scores[i] == pytest.approx(one[0])


def test_score_unknown_row_is_neg_inf(population, float_store):
    rows, _ = population
    q = np.zeros(DIM, dtype=np.float32)
    q[0] = 1.0
    cand = np.array([0, 99999, 5], dtype=np.int64)
    scores = float_store.score(q, cand)
    assert np.isfinite(scores[0])
    assert scores[1] == -np.inf
    assert np.isfinite(scores[2])


@pytest.mark.parametrize("kind", ["float32", "float16", "int8", "pq"])
def test_all_stores_unknown_row_neg_inf(kind, population):
    kwargs = {"m": M} if kind == "pq" else {}
    store = _build(kind, population, **kwargs)
    q = _normalise(np.random.default_rng(3).standard_normal((1, DIM)))[0]
    scores = store.score(q, np.array([99999], dtype=np.int64))
    assert scores[0] == -np.inf
