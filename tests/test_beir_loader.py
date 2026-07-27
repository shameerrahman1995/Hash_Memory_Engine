"""Tests for the offline BEIR-format loader against datasets/tiny.

No network access is performed; only the local tiny dataset and the static URL
map are exercised.
"""
from __future__ import annotations

import os

from hme.eval.beir_loader import BEIR_URLS, load_beir

_TINY = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "datasets", "tiny",
)


def test_load_tiny_counts():
    corpus, queries, qrels = load_beir(_TINY)
    assert len(corpus) == 4
    assert len(queries) == 3
    assert len(qrels) == 3


def test_corpus_doc_fields():
    corpus, _, _ = load_beir(_TINY)
    assert "text" in corpus["doc-1"]
    assert "title" in corpus["doc-1"]
    assert corpus["doc-1"]["title"] == "Password reset"


def test_qrels_shape():
    _, _, qrels = load_beir(_TINY)
    assert qrels["q-1"] == {"doc-1": 1}
    assert qrels["q-2"] == {"doc-2": 1}
    assert qrels["q-3"] == {"doc-3": 1}


def test_beir_urls_are_https():
    for name in ("scifact", "quora", "nfcorpus"):
        assert name in BEIR_URLS
        assert BEIR_URLS[name].startswith("https://")
        assert BEIR_URLS[name].endswith(".zip")
