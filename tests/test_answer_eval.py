"""Offline tests for the end-to-end answer + no-answer eval (Deliverable C).

All offline: hashing embedder, in-memory store, small synthetic corpus of six
docs with distinct facts and one matching query each.  The hashing embedder's
cosine scale differs from sentence-transformers, so ``answer_min_score`` is
tuned here for the hashing backend (a value that admits the trivially answerable
queries while refusing the clearly out-of-corpus trivia questions).

Deterministic and fast: no network, no model download.
"""
from __future__ import annotations

import pytest

from hme import Config, HashMemoryEngine
from hme.eval.answer_eval import (
    evaluate_answers,
    evaluate_no_answer,
    no_answer_questions,
)
from hme.eval.runner import ingest_corpus


# min_score tuned for the HASHING embedder (its cosine scale differs from ST);
# admits the answerable queries below (top score >= 0.28) while refusing the
# out-of-corpus trivia (all top scores < 0.28).
_MIN_SCORE = 0.28


_CORPUS = {
    "d1": {"title": "Photosynthesis",
           "text": "Photosynthesis is the process by which green plants convert "
                   "sunlight into chemical energy stored as glucose."},
    "d2": {"title": "Water boiling",
           "text": "Water boils at 100 degrees Celsius at standard atmospheric "
                   "pressure at sea level."},
    "d3": {"title": "Speed of light",
           "text": "The speed of light in a vacuum is approximately 299792 "
                   "kilometers per second."},
    "d4": {"title": "Human heart",
           "text": "The human heart has four chambers namely two atria and two "
                   "ventricles that pump blood."},
    "d5": {"title": "DNA",
           "text": "DNA carries the genetic instructions used in the growth and "
                   "functioning of living organisms."},
    "d6": {"title": "Gravity",
           "text": "Gravity is the force by which a planet or other body draws "
                   "objects toward its center."},
}

_QUERIES = {
    "q1": "How do green plants convert sunlight into chemical energy stored as glucose?",
    "q2": "At what temperature does water boil at standard atmospheric pressure?",
    "q3": "What is the speed of light in a vacuum?",
    "q4": "How many chambers does the human heart have namely atria and ventricles?",
    "q5": "What carries the genetic instructions in living organisms?",
    "q6": "What force draws objects toward a planet or body center?",
}

# source == document_id == doc_id after ingest_corpus, so gold doc ids are the
# corpus keys.
_QRELS = {
    "q1": {"d1": 1},
    "q2": {"d2": 1},
    "q3": {"d3": 1},
    "q4": {"d4": 1},
    "q5": {"d5": 1},
    "q6": {"d6": 1},
}


@pytest.fixture()
def engine():
    cfg = Config(
        store_dir=":memory:",
        embedding_backend="hashing",
        binary_bits=256,
        first_stage_candidates=100,
        rerank_backend="int8",
        answer_min_score=_MIN_SCORE,
    )
    eng = HashMemoryEngine(cfg)
    ingest_corpus(eng, _CORPUS)
    eng.finalize()
    yield eng
    eng.close()


def test_no_answer_questions_shape():
    qs = no_answer_questions()
    assert isinstance(qs, list)
    assert len(qs) >= 10
    assert all(isinstance(q, str) and q.strip() for q in qs)
    assert len(set(qs)) == len(qs)  # no duplicates


def test_citation_correctness_high_on_answerable(engine):
    result = evaluate_answers(engine, _QUERIES, _QRELS,
                              min_score=_MIN_SCORE, sample=100)
    # Every answerable query is evaluated.
    assert result["evaluated"] == len(_QUERIES)
    # Trivially answerable: the gold doc should be cited for (nearly) all.
    assert result["citation_correctness"] >= 0.8
    # Rates live in [0, 1].
    for key in ("citation_correctness", "groundedness", "answer_rate"):
        assert 0.0 <= result[key] <= 1.0
    # Extractive EchoLLM: non-refused answers are quoted from a retrieved chunk.
    assert result["groundedness"] >= 0.8
    # Factual correctness / hallucination are NOT measured offline.
    assert result["factual_correctness"] is None
    assert result["hallucination_rate"] is None


def test_answer_rate_high_on_answerable(engine):
    result = evaluate_answers(engine, _QUERIES, _QRELS,
                              min_score=_MIN_SCORE, sample=100)
    # The synthetic queries all clear the min-score floor, so few/no refusals.
    assert result["answer_rate"] >= 0.8


def test_refusal_rate_high_on_out_of_corpus(engine):
    result = evaluate_no_answer(engine, no_answer_questions(),
                                min_score=_MIN_SCORE)
    assert result["total"] == len(no_answer_questions())
    # Out-of-corpus trivia should be refused (ideally all of them).
    assert result["refusal_rate"] >= 0.8


def test_refused_answers_have_empty_sources(engine):
    # A blatantly off-topic question must refuse -> empty .sources.
    res = engine.answer("Who won the 2010 FIFA World Cup?",
                        top_k=5, mode="binary_rerank")
    assert res.sources == []


def test_sample_limits_evaluated(engine):
    result = evaluate_answers(engine, _QUERIES, _QRELS,
                              min_score=_MIN_SCORE, sample=3)
    assert result["evaluated"] == 3
