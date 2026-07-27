"""Unit tests for the IR metrics with hand-built qrels / runs.

Every expected value is computed by hand so a regression in the metric code is
caught immediately.
"""
from __future__ import annotations

import math

import pytest

from hme.eval.metrics import (
    evaluate_run,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


# One query, one relevant doc (doc-1).
QRELS = {"q1": {"doc-1": 1}}


PERFECT_RUN = {"q1": {"doc-1": 10.0, "x": 1.0, "y": 0.5}}
RANK2_RUN = {"q1": {"decoy": 10.0, "doc-1": 5.0, "z": 1.0}}
WRONG_RUN = {"q1": {"a": 10.0, "b": 5.0, "c": 1.0}}


def test_perfect_run():
    assert recall_at_k(QRELS, PERFECT_RUN, 1) == 1.0
    assert recall_at_k(QRELS, PERFECT_RUN, 5) == 1.0
    assert recall_at_k(QRELS, PERFECT_RUN, 10) == 1.0
    assert mrr(QRELS, PERFECT_RUN) == 1.0
    assert ndcg_at_k(QRELS, PERFECT_RUN, 10) == pytest.approx(1.0)
    assert precision_at_k(QRELS, PERFECT_RUN, 1) == 1.0


def test_relevant_at_rank_2():
    assert recall_at_k(QRELS, RANK2_RUN, 1) == 0.0
    assert recall_at_k(QRELS, RANK2_RUN, 5) == 1.0
    assert recall_at_k(QRELS, RANK2_RUN, 10) == 1.0
    assert mrr(QRELS, RANK2_RUN) == 0.5
    # DCG = 1/log2(2+1); IDCG = 1/log2(1+1) = 1 -> NDCG = 1/log2(3).
    expected = 1.0 / math.log2(3)
    assert ndcg_at_k(QRELS, RANK2_RUN, 10) == pytest.approx(expected, abs=1e-9)
    assert abs(expected - 0.6309) < 1e-3
    assert precision_at_k(QRELS, RANK2_RUN, 1) == 0.0


def test_totally_wrong_run():
    assert recall_at_k(QRELS, WRONG_RUN, 1) == 0.0
    assert recall_at_k(QRELS, WRONG_RUN, 5) == 0.0
    assert recall_at_k(QRELS, WRONG_RUN, 10) == 0.0
    assert mrr(QRELS, WRONG_RUN) == 0.0
    assert ndcg_at_k(QRELS, WRONG_RUN, 10) == 0.0
    assert precision_at_k(QRELS, WRONG_RUN, 1) == 0.0


def test_query_without_relevant_is_skipped():
    # q2 has no positive-graded doc -> skipped entirely; only q1 counts.
    qrels = {"q1": {"doc-1": 1}, "q2": {"doc-9": 0}}
    run = {"q1": {"doc-1": 5.0}, "q2": {"doc-1": 5.0}}
    assert recall_at_k(qrels, run, 1) == 1.0
    assert mrr(qrels, run) == 1.0
    # No scorable queries at all -> 0.0 (not NaN).
    empty = {"qx": {"doc": 0}}
    assert recall_at_k(empty, {"qx": {"doc": 1.0}}, 1) == 0.0
    assert mrr(empty, {"qx": {"doc": 1.0}}) == 0.0


def test_evaluate_run_keys():
    report = evaluate_run(QRELS, PERFECT_RUN, k_values=(1, 5, 10))
    assert set(report.keys()) == {
        "Recall@1", "Recall@5", "Recall@10", "P@1", "MRR", "NDCG@10",
    }
    assert report["Recall@1"] == 1.0
    assert report["MRR"] == 1.0
    assert report["NDCG@10"] == pytest.approx(1.0)
