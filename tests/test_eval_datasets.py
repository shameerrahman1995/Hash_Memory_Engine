"""Tests for the synthetic dataset helpers."""
from __future__ import annotations

import os

import pytest

from hme.eval.beir_loader import load_beir
from hme.eval.datasets import (
    add_duplicates,
    load_jsonl,
    semantic_pairs,
    write_tiny_dataset,
)

_TINY = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "datasets", "tiny",
)


def _tiny_corpus():
    corpus, _, _ = load_beir(_TINY)
    return corpus


def test_add_duplicates_zero_pct_no_dupes():
    corpus = _tiny_corpus()
    out = add_duplicates(corpus, 0.0)
    assert len(out) == len(corpus)
    assert set(out.keys()) == set(corpus.keys())


def test_add_duplicates_grows_and_deep_equals_source():
    corpus = _tiny_corpus()
    out = add_duplicates(corpus, 0.5)
    assert len(out) > len(corpus)
    dup_ids = [k for k in out if k.startswith("duplicate-")]
    assert dup_ids  # at least one duplicate was added
    for dup_id in dup_ids:
        # id form: "duplicate-{n}-{srcid}" -> recover source id.
        src_id = dup_id.split("-", 2)[2]
        assert out[dup_id] == corpus[src_id]
        # deep copy: mutating the duplicate must not touch the source.
        assert out[dup_id] is not corpus[src_id]


def test_add_duplicates_out_of_range_raises():
    corpus = _tiny_corpus()
    with pytest.raises(ValueError):
        add_duplicates(corpus, 1.0)
    with pytest.raises(ValueError):
        add_duplicates(corpus, -0.1)


def test_write_tiny_dataset_roundtrip(tmp_path):
    folder = write_tiny_dataset(str(tmp_path))
    corpus, queries, qrels = load_beir(folder)
    assert len(corpus) == 4
    assert len(queries) == 3
    assert len(qrels) == 3


def test_semantic_pairs_structure():
    pairs = semantic_pairs()
    assert "similar" in pairs
    assert "different" in pairs
    assert isinstance(pairs["similar"], list)
    assert isinstance(pairs["different"], list)
    assert all(isinstance(group, list) for group in pairs["similar"])


def test_load_jsonl_reads_corpus():
    rows = load_jsonl(os.path.join(_TINY, "corpus.jsonl"))
    assert len(rows) == 4
    assert all("_id" in row for row in rows)
