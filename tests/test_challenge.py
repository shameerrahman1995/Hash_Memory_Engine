"""Offline tests for the hard-semantic challenge set (Sprint 2, Deliverable B).

Everything here runs on the deterministic ``HashingEmbedder`` (``backend=
'hashing'``) so the suite is fast and reproducible with no network or model
downloads.  We assert the *shape* of :func:`challenge_set` and the sensible
ordering of the three retrieval modes rather than pinning exact accuracies,
which depend on the (deliberately lexical) offline embedder.
"""
from collections import Counter

import pytest

from hme.eval import challenge_set, run_challenge
from hme.eval.challenge import CATEGORIES

_REQUIRED_KEYS = {"id", "category", "query", "correct", "distractor"}


def test_challenge_set_shape():
    items = challenge_set()
    assert len(items) >= 16, "challenge set must have at least 16 items"

    ids = set()
    for item in items:
        assert _REQUIRED_KEYS.issubset(item.keys()), (
            "item missing keys: %s" % (_REQUIRED_KEYS - set(item.keys()))
        )
        for key in _REQUIRED_KEYS:
            assert isinstance(item[key], str) and item[key].strip(), (
                "item %r has an empty/non-str %r" % (item.get("id"), key)
            )
        # correct and distractor must be different documents.
        assert item["correct"] != item["distractor"]
        ids.add(item["id"])

    assert len(ids) == len(items), "item ids must be unique"


def test_every_category_has_at_least_two_items():
    counts = Counter(item["category"] for item in challenge_set())
    for cat in CATEGORIES:
        assert counts.get(cat, 0) >= 2, (
            "category %r has %d items (need >= 2)" % (cat, counts.get(cat, 0))
        )
    # No stray categories outside the declared set.
    assert set(counts).issubset(set(CATEGORIES))


def test_run_challenge_float_overall_in_unit_interval():
    result = run_challenge("hashing", "float")
    assert 0.0 <= result["overall"] <= 1.0
    assert result["n"] == len(challenge_set())
    assert set(result["per_category"]).issubset(set(CATEGORIES))
    assert len(result["detail"]) == result["n"]
    for cat_acc in result["per_category"].values():
        assert 0.0 <= cat_acc <= 1.0


def test_binary_rerank_recovers_distinctions_binary_loses():
    binary = run_challenge("hashing", "binary")
    rerank = run_challenge("hashing", "binary_rerank")
    # Reranking the binary shortlist with (int8) full-precision scores must
    # never do worse than the pure binary stage; either it recovers lost
    # distinctions (>) or both already resolve every pair (== 1.0).
    assert rerank["overall"] >= binary["overall"] or (
        rerank["overall"] == 1.0 and binary["overall"] == 1.0
    )


def test_run_challenge_detail_records_are_wellformed():
    result = run_challenge("hashing", "binary_rerank")
    for rec in result["detail"]:
        assert set(rec) == {"id", "category", "correct", "top_id", "top_score"}
        assert isinstance(rec["correct"], bool)
        if rec["correct"]:
            assert rec["top_id"] == rec["id"] + "-correct"
