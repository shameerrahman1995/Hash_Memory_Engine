"""Hard-semantic challenge set for the Hash Memory Engine (Sprint 2, Deliverable B).

A small, PERMANENT probe suite for the tiny-but-critical distinctions that a
purely binary (Hamming) shortlist is most likely to lose: negations, single
number/date/version swaps, abbreviation vs expansion, spelling wobble, very
short queries and outright opposite facts.

Each item pairs two near-identical SHORT documents that state OPPOSITE or
DIFFERENT facts (a ``correct`` and a ``distractor``); a natural-language
``query`` is written to retrieve the ``correct`` one.  :func:`run_challenge`
ingests the two docs into a fresh in-memory engine, searches in a given mode,
and scores an item CORRECT when the top-1 result is the ``correct`` document.

Running the same items across ``float`` / ``binary`` / ``binary_rerank(int8)``
shows where the binary stage collapses a pair the float rerank can still tell
apart.  numpy + stdlib + hme only; fully deterministic (the offline
``HashingEmbedder`` is used for the ``hashing`` backend).
"""
from __future__ import annotations

from typing import Dict, List

from ..config import Config
from ..pipeline import HashMemoryEngine

__all__ = [
    "challenge_set",
    "CATEGORIES",
    "run_challenge",
]


# The eight distinction families probed by the suite; every one has >=2 items.
CATEGORIES: List[str] = [
    "negation",
    "numbers",
    "dates",
    "versions",
    "abbreviations",
    "spelling",
    "short_query",
    "opposite_facts",
]


def challenge_set() -> List[dict]:
    """Return the permanent challenge items.

    Each item is a dict with keys ``{id, category, query, correct, distractor}``
    where ``correct`` and ``distractor`` are two near-identical short documents
    stating opposite / different facts, and ``query`` is written so that the
    intended answer is ``correct``.

    The set is intentionally hand-authored (not generated) so it stays stable
    across runs and can be reasoned about item by item.
    """
    items: List[dict] = [
        # -------------------------------------------------------- negation
        {
            "id": "neg-01",
            "category": "negation",
            "query": "Did the treatment increase the risk of the disease?",
            "correct": "The treatment increased the risk of the disease.",
            "distractor": "The treatment did not increase the risk of the disease.",
        },
        {
            "id": "neg-02",
            "category": "negation",
            "query": "Is the medication safe to take during pregnancy?",
            "correct": "The medication is safe to take during pregnancy.",
            "distractor": "The medication is not safe to take during pregnancy.",
        },
        {
            "id": "neg-03",
            "category": "negation",
            "query": "Was the drug approved by the regulator?",
            "correct": "The drug was approved by the regulator.",
            "distractor": "The drug was not approved by the regulator.",
        },
        # --------------------------------------------------------- numbers
        {
            "id": "num-01",
            "category": "numbers",
            "query": "What is the free storage limit — is it 15 GB?",
            "correct": "The free storage limit is 15 GB per account.",
            "distractor": "The free storage limit is 50 GB per account.",
        },
        {
            "id": "num-02",
            "category": "numbers",
            "query": "How many participants completed the study, around 200?",
            "correct": "A total of 200 participants completed the study.",
            "distractor": "A total of 800 participants completed the study.",
        },
        {
            "id": "num-03",
            "category": "numbers",
            "query": "What refund rate did the report find — was it 3 percent?",
            "correct": "The report found a refund rate of 3 percent.",
            "distractor": "The report found a refund rate of 30 percent.",
        },
        # ----------------------------------------------------------- dates
        {
            "id": "date-01",
            "category": "dates",
            "query": "When was the contract signed — in 2019?",
            "correct": "The contract was signed in March 2019.",
            "distractor": "The contract was signed in March 2021.",
        },
        {
            "id": "date-02",
            "category": "dates",
            "query": "What is the launch date, is it January 12?",
            "correct": "The product launch is scheduled for January 12.",
            "distractor": "The product launch is scheduled for January 21.",
        },
        # -------------------------------------------------------- versions
        {
            "id": "ver-01",
            "category": "versions",
            "query": "Is Python version 3.11 supported by the library?",
            "correct": "Version 3.11 is supported by the library.",
            "distractor": "Version 3.12 is supported by the library.",
        },
        {
            "id": "ver-02",
            "category": "versions",
            "query": "Which release fixes the bug, is it v2.4.0?",
            "correct": "The bug is fixed in release v2.4.0 of the tool.",
            "distractor": "The bug is fixed in release v2.5.0 of the tool.",
        },
        # --------------------------------------------------- abbreviations
        {
            "id": "abbr-01",
            "category": "abbreviations",
            "query": "What does the guidance say about the CDC recommendation?",
            "correct": "The CDC recommendation on the vaccine is described here.",
            "distractor": "The FDA recommendation on the vaccine is described here.",
        },
        {
            "id": "abbr-02",
            "category": "abbreviations",
            "query": "What is the API rate limit for the service?",
            "correct": "The API rate limit for the service is documented here.",
            "distractor": "The CPU usage limit for the service is documented here.",
        },
        # --------------------------------------------------------- spelling
        {
            "id": "spell-01",
            "category": "spelling",
            "query": "How do I recieve my acount password reset email?",
            "correct": "How to receive your account password reset email.",
            "distractor": "How to cancel your account subscription renewal email.",
        },
        {
            "id": "spell-02",
            "category": "spelling",
            "query": "What is the wether forcast for tomorow morning?",
            "correct": "The weather forecast for tomorrow morning is provided here.",
            "distractor": "The traffic forecast for tomorrow morning is provided here.",
        },
        # ------------------------------------------------------ short_query
        {
            "id": "short-01",
            "category": "short_query",
            "query": "refund policy",
            "correct": "This section explains the refund policy in full.",
            "distractor": "This section explains the return shipping policy in full.",
        },
        {
            "id": "short-02",
            "category": "short_query",
            "query": "reset password",
            "correct": "Steps to reset your password are listed below.",
            "distractor": "Steps to change your password hint are listed below.",
        },
        # --------------------------------------------------- opposite_facts
        {
            "id": "opp-01",
            "category": "opposite_facts",
            "query": "Did sales go up last quarter?",
            "correct": "Sales rose sharply last quarter compared with the prior one.",
            "distractor": "Sales fell sharply last quarter compared with the prior one.",
        },
        {
            "id": "opp-02",
            "category": "opposite_facts",
            "query": "Is the service currently online?",
            "correct": "The service is currently online and fully operational.",
            "distractor": "The service is currently offline and under maintenance.",
        },
    ]
    return items


def _build_engine(embedder_backend: str, mode: str, binary_bits: int,
                  rerank: str) -> HashMemoryEngine:
    """Construct a fresh in-memory engine for one challenge item.

    ``rerank_backend`` is only the quantised store (``rerank``) when the run
    exercises ``binary_rerank``; every other mode keeps plain float vectors so
    ``finalize`` is a no-op and the float / binary paths are unaffected.
    """
    cfg = Config(
        store_dir=":memory:",
        embedding_backend=embedder_backend,
        binary_bits=binary_bits,
        rerank_backend=(rerank if mode == "binary_rerank" else "float"),
        # Two tiny single-chunk docs per engine; keep them one chunk each.
        chunk_size=200,
        chunk_overlap=20,
        first_stage_candidates=10,
        top_k=2,
    )
    return HashMemoryEngine(cfg)


def run_challenge(embedder_backend: str, mode: str, binary_bits: int = 256,
                  rerank: str = "int8") -> dict:
    """Score the challenge set for one embedder backend and one retrieval mode.

    For every item a FRESH :class:`HashMemoryEngine` is built, the ``correct``
    and ``distractor`` docs are ingested (their ``source`` / ``document_id`` are
    ``id + "-correct"`` / ``id + "-distractor"``), the engine is finalised, and
    the ``query`` is searched with ``top_k=2`` in ``mode``.  The item is CORRECT
    when the top-1 result's ``document_id`` is the ``correct`` doc.

    Args:
        embedder_backend: ``"hashing"`` or ``"sentence-transformers"``.
        mode: ``"float"`` | ``"binary"`` | ``"binary_rerank"``.
        binary_bits: Binary code width (default 256).
        rerank: Quantised rerank store kind used only for ``binary_rerank``
            (default ``"int8"``).

    Returns:
        ``{"overall": float, "per_category": {cat: float}, "n": int,
        "detail": [ {id, category, correct: bool, top_id, top_score}, ... ]}``.
    """
    items = challenge_set()
    detail: List[dict] = []
    cat_hits: Dict[str, int] = {}
    cat_total: Dict[str, int] = {}
    hits = 0

    for item in items:
        engine = _build_engine(embedder_backend, mode, binary_bits, rerank)
        correct_id = item["id"] + "-correct"
        distractor_id = item["id"] + "-distractor"
        try:
            engine.ingest_text(
                item["correct"], source=correct_id, title=correct_id,
                document_id=correct_id,
            )
            engine.ingest_text(
                item["distractor"], source=distractor_id, title=distractor_id,
                document_id=distractor_id,
            )
            engine.finalize()

            results = engine.search(item["query"], top_k=2, mode=mode)
            top_id = results[0].document_id if results else None
            top_score = float(results[0].score) if results else None
        finally:
            engine.close()

        is_correct = top_id == correct_id
        hits += int(is_correct)
        cat = item["category"]
        cat_hits[cat] = cat_hits.get(cat, 0) + int(is_correct)
        cat_total[cat] = cat_total.get(cat, 0) + 1
        detail.append({
            "id": item["id"],
            "category": cat,
            "correct": bool(is_correct),
            "top_id": top_id,
            "top_score": top_score,
        })

    n = len(items)
    per_category = {
        cat: (cat_hits[cat] / cat_total[cat]) for cat in cat_total
    }
    return {
        "overall": (hits / n) if n else 0.0,
        "per_category": per_category,
        "n": n,
        "detail": detail,
    }
