"""Synthetic dataset helpers for the evaluation harness.

Covers the reading of ``.jsonl`` files, the exact-duplicate injection used to
demonstrate content-addressed dedup (plan Phase 4), the paraphrase/semantic
fixtures used for similarity testing (plan Phase 2), and the tiny 4-document
BEIR-format dataset used by the fast, offline test-suite.

numpy + stdlib only.
"""
from __future__ import annotations

import copy
import json
import os
import random
from typing import Dict, List

__all__ = [
    "load_jsonl",
    "add_duplicates",
    "make_near_duplicates",
    "semantic_pairs",
    "write_tiny_dataset",
]


def load_jsonl(path: str) -> List[dict]:
    """Read a ``.jsonl`` file into a list of dicts (blank lines skipped)."""
    rows: List[dict] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def add_duplicates(corpus: dict, duplicate_percentage: float,
                   seed: int = 42) -> dict:
    """Return a copy of ``corpus`` with exact-duplicate documents injected.

    Implements the testing plan's algorithm verbatim: enough duplicates are
    added so that roughly ``duplicate_percentage`` of the *resulting* corpus is
    duplicated content.  The count therefore uses
    ``pct / (1 - pct)`` scaling::

        duplicate_count = int(len(ids) * pct / max(1 - pct, 1e-4))

    Each duplicate is a ``deepcopy`` of a randomly chosen source document,
    stored under a fresh id ``"duplicate-{n}-{srcid}"`` so retrieval and dedup
    can trace it back to its origin.

    Args:
        corpus: ``{doc_id: {"title", "text"}}`` mapping.
        duplicate_percentage: Fraction in ``[0, 1)`` of the result to duplicate.
        seed: RNG seed for reproducible source selection.

    Returns:
        A new corpus dict (the original is not mutated).

    Raises:
        ValueError: If ``duplicate_percentage`` is outside ``[0, 1)``.
    """
    pct = duplicate_percentage
    if not (0.0 <= pct < 1.0):
        raise ValueError(
            f"duplicate_percentage must be in [0, 1); got {pct!r}"
        )

    result = {doc_id: copy.deepcopy(doc) for doc_id, doc in corpus.items()}
    ids = list(corpus.keys())
    if not ids or pct == 0.0:
        return result

    rng = random.Random(seed)
    duplicate_count = int(len(ids) * pct / max(1 - pct, 1e-4))
    chosen = rng.choices(ids, k=duplicate_count)
    for n, src_id in enumerate(chosen):
        new_id = f"duplicate-{n}-{src_id}"
        result[new_id] = copy.deepcopy(corpus[src_id])
    return result


def make_near_duplicates(text: str) -> List[str]:
    """Return a few paraphrase variants of ``text`` for similarity testing.

    These are surface-level rewrites (casing, punctuation, filler words,
    reordering) that a *semantic* embedder should map close together but a
    purely lexical one may not.  Used by the Phase 2 similarity fixtures.
    """
    stripped = text.strip()
    lowered = stripped.lower()
    no_trailing = stripped.rstrip(".!?")
    return [
        stripped,
        lowered,
        no_trailing + ".",
        f"In other words, {lowered}",
        f"{no_trailing}, to put it simply.",
    ]


def semantic_pairs() -> Dict[str, List[List[str]]]:
    """Return labelled groups of similar / different sentences (plan Phase 2).

    Structure::

        {"similar":   [[...paraphrases...], [...paraphrases...]],
         "different": [[...unrelated sentences...]]}

    Sentences within a ``similar`` group mean the same thing; the ``different``
    group holds mutually unrelated sentences.  A good semantic embedder scores
    high within similar groups and low across the different group.
    """
    return {
        "similar": [
            [
                "How do I reset my password?",
                "What is the process to change my forgotten password?",
                "I need to recover access to my account credentials.",
                "Help me set a new password because I lost mine.",
            ],
            [
                "When will I get my refund?",
                "How long does it take to receive a refund?",
                "What is the timeline for money to be returned to me?",
                "After how many days is a refund paid back?",
            ],
        ],
        "different": [
            [
                "The cat sat quietly on the warm windowsill.",
                "Quarterly revenue grew by twelve percent this year.",
                "Photosynthesis converts sunlight into chemical energy.",
                "The train to Boston departs at nine in the morning.",
            ],
        ],
    }


# The canonical tiny dataset used by the fast offline tests: 4 docs (doc-4 is
# an exact duplicate of doc-1 to exercise dedup), 3 queries, 3 qrels.
_TINY_CORPUS = [
    {"_id": "doc-1", "title": "Password reset",
     "text": ("Password resets require email verification. "
              "The verification link expires after 30 minutes.")},
    {"_id": "doc-2", "title": "Refunds",
     "text": "Approved refunds are returned within seven working days."},
    {"_id": "doc-3", "title": "Python installation",
     "text": "Install Python 3.12 from the official Python website."},
    {"_id": "doc-4", "title": "Duplicate password reset",
     "text": ("Password resets require email verification. "
              "The verification link expires after 30 minutes.")},
]

_TINY_QUERIES = [
    {"_id": "q-1", "text": "How do I verify a password reset?"},
    {"_id": "q-2", "text": "How long does a refund take?"},
    {"_id": "q-3", "text": "Which Python version should I install?"},
]

# (query-id, corpus-id, score)
_TINY_QRELS = [
    ("q-1", "doc-1", 1),
    ("q-2", "doc-2", 1),
    ("q-3", "doc-3", 1),
]


def write_tiny_dataset(folder: str) -> str:
    """Write the canonical tiny BEIR-format dataset into ``folder``.

    Creates ``corpus.jsonl``, ``queries.jsonl`` and ``qrels/test.tsv`` so the
    folder round-trips through :func:`hme.eval.beir_loader.load_beir`.

    Args:
        folder: Destination directory (created if missing).

    Returns:
        The ``folder`` path.
    """
    os.makedirs(folder, exist_ok=True)
    os.makedirs(os.path.join(folder, "qrels"), exist_ok=True)

    with open(os.path.join(folder, "corpus.jsonl"), "w", encoding="utf-8") as fh:
        for row in _TINY_CORPUS:
            fh.write(json.dumps(row) + "\n")

    with open(os.path.join(folder, "queries.jsonl"), "w", encoding="utf-8") as fh:
        for row in _TINY_QUERIES:
            fh.write(json.dumps(row) + "\n")

    with open(os.path.join(folder, "qrels", "test.tsv"), "w",
              encoding="utf-8") as fh:
        fh.write("query-id\tcorpus-id\tscore\n")
        for qid, doc_id, score in _TINY_QRELS:
            fh.write(f"{qid}\t{doc_id}\t{score}\n")

    return folder
