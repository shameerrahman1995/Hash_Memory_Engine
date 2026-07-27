"""End-to-end answer + no-answer evaluation (Sprint 2, Deliverable C).

This measures the *retrieval-and-answer* behaviour of the engine end to end,
using the offline :class:`~hme.llm.EchoLLM` by default (extractive, grounded)
with an optional real-LLM hook.  Three quantities are reported over a sample of
answerable queries:

* ``citation_correctness`` -- fraction where a gold doc id (from ``qrels[qid]``)
  is among the answer's cited ``.sources`` (source == doc_id after
  :func:`~hme.eval.runner.ingest_corpus`).
* ``groundedness`` -- among NON-refused answers, the fraction whose answer text
  overlaps a retrieved chunk (shared meaningful substring / >= k word overlap).
* ``answer_rate`` -- fraction of sampled queries that produced an answer (i.e.
  were not refused: ``.sources`` non-empty).

and, on a set of clearly out-of-corpus questions:

* ``refusal_rate`` -- fraction where the engine refused (``.sources == []``).
  Higher is better.

IMPORTANT: because the offline EchoLLM is *extractive* (it can only quote
retrieved text), it cannot hallucinate free-form claims.  Therefore
factual-correctness / hallucination-rate are NOT measured here; they require a
real generative LLM (``--llm openai`` + an API key).  We never fabricate those
numbers.

numpy + stdlib + hme only.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional

__all__ = [
    "no_answer_questions",
    "evaluate_answers",
    "evaluate_no_answer",
]


_WORD_RE = re.compile(r"[A-Za-z0-9]+")

# Words that carry little topical signal; ignored when measuring the overlap of
# an answer against a retrieved chunk so groundedness reflects *content* reuse.
_STOPWORDS = frozenset(
    """a an the of to and or in on at for is are was were be been being this that
    these those with as by from it its into than then so such not no nor can could
    will would may might do does did have has had we you they he she i our your their
    """.split()
)


def _content_tokens(text: str) -> List[str]:
    """Lower-cased alphanumeric tokens with trivial stopwords removed."""
    return [w for w in (t.lower() for t in _WORD_RE.findall(text)) if w not in _STOPWORDS]


def _answer_body(answer: str) -> str:
    """Strip the EchoLLM's trailing ``Sources:`` block from the answer text.

    The extractive echo appends a ``Sources:`` list of source labels; those are
    doc ids, not answer content, so we drop them before the groundedness check
    (otherwise the doc id itself could count as "overlap").
    """
    lines = answer.splitlines()
    out = []
    for line in lines:
        if line.strip().lower() == "sources:":
            break
        out.append(line)
    return "\n".join(out).strip()


def _grounded_in_chunk(answer: str, chunk_text: str, min_overlap: int = 4) -> bool:
    """True if ``answer`` shares meaningful content with ``chunk_text``.

    Robust to the EchoLLM's extractive output (which quotes whole sentences) as
    well as to a real LLM's paraphrase: we accept either a shared contiguous
    word-run (>= 5 words, catches verbatim extraction) OR a bag-of-words content
    overlap of at least ``min_overlap`` distinct tokens.
    """
    ans_tokens = _content_tokens(answer)
    chunk_tokens = _content_tokens(chunk_text)
    if not ans_tokens or not chunk_tokens:
        return False

    # 1) Contiguous run: a 5-gram of the answer appearing verbatim in the chunk
    #    is strong evidence the text was drawn from that chunk.
    run = min(5, len(ans_tokens))
    if run >= 3:
        chunk_join = " " + " ".join(chunk_tokens) + " "
        for i in range(len(ans_tokens) - run + 1):
            gram = " " + " ".join(ans_tokens[i:i + run]) + " "
            if gram in chunk_join:
                return True

    # 2) Bag-of-words overlap of distinct content tokens.
    shared = set(ans_tokens) & set(chunk_tokens)
    # Scale the requirement down for very short answers so a two-word extract
    # from the chunk still counts.
    need = min(min_overlap, len(set(ans_tokens)))
    return len(shared) >= max(2, need)


def no_answer_questions() -> List[str]:
    """~10 questions clearly OUTSIDE a scientific / BEIR corpus.

    Pop-culture, geography and general-trivia questions unrelated to the kind of
    biomedical / scientific claims a corpus such as scifact contains.  A
    well-behaved engine should refuse all of these (nothing relevant retrieved,
    or best similarity below the configured floor).
    """
    return [
        "What is the capital of France?",
        "Who won the 2010 FIFA World Cup?",
        "How many strings does a standard guitar have?",
        "Who directed the movie Titanic?",
        "What year did the Berlin Wall fall?",
        "What is the tallest mountain in the world?",
        "Who wrote the play Romeo and Juliet?",
        "What currency is used in Japan?",
        "How many players are on a basketball team on the court?",
        "Which planet is known as the Red Planet?",
    ]


def evaluate_answers(engine, queries: Dict[str, str], qrels: Dict[str, dict],
                     min_score: float, sample: int = 100,
                     llm=None) -> dict:
    """Evaluate answering quality on a sample of *answerable* queries.

    For up to ``sample`` queries that have gold qrels, call
    ``engine.answer(q, top_k=5, mode='binary_rerank', llm=llm)`` and compute
    citation_correctness, groundedness and answer_rate.  A separate
    ``engine.search`` (same ``top_k`` / mode) supplies the retrieved chunk texts
    used for the groundedness check (an AnswerResult carries only source ids and
    chunk ids, not the raw chunk text).

    Note: ``min_score`` is informational here -- the no-answer guard is driven by
    the engine's ``config.answer_min_score`` (set by the caller before ingest).
    It is echoed back in the returned dict for provenance.

    Returns a dict with the three rates plus supporting counts.
    """
    top_k = 5
    mode = "binary_rerank"

    # Only queries that actually have a gold relevant doc are "answerable".
    answerable_qids = [qid for qid in queries if qrels.get(qid)]
    answerable_qids = answerable_qids[:sample]

    evaluated = 0
    answered = 0             # not refused (.sources non-empty)
    citation_hits = 0        # gold doc id in .sources (over answered)
    grounded = 0             # answer text overlaps a retrieved chunk (over answered)

    for qid in answerable_qids:
        qtext = queries[qid]
        gold_docs = set(qrels.get(qid, {}).keys())
        if not gold_docs:
            continue
        evaluated += 1

        result = engine.answer(qtext, top_k=top_k, mode=mode, llm=llm)
        refused = not result.sources
        if refused:
            continue
        answered += 1

        # Citation correctness: any gold doc id among the cited sources.
        if gold_docs & set(result.sources):
            citation_hits += 1

        # Groundedness: the answer text must overlap one retrieved chunk.  We
        # re-run retrieval to recover the chunk *texts* (the AnswerResult does
        # not carry them).  Uses the same mode / top_k the answer used.
        body = _answer_body(result.answer)
        chunks = engine.search(qtext, top_k=top_k, mode=mode)
        if any(_grounded_in_chunk(body, r.text) for r in chunks):
            grounded += 1

    citation_correctness = (citation_hits / answered) if answered else 0.0
    groundedness = (grounded / answered) if answered else 0.0
    answer_rate = (answered / evaluated) if evaluated else 0.0

    return {
        "citation_correctness": float(citation_correctness),
        "groundedness": float(groundedness),
        "answer_rate": float(answer_rate),
        "evaluated": int(evaluated),
        "answered": int(answered),
        "refused": int(evaluated - answered),
        "citation_hits": int(citation_hits),
        "grounded": int(grounded),
        "sample": int(sample),
        "top_k": top_k,
        "mode": mode,
        "min_score": float(min_score),
        "llm": getattr(llm, "name", "echo") if llm is not None else "echo",
        # Factual correctness / hallucination require a REAL generative LLM; the
        # extractive EchoLLM cannot produce (or hallucinate) free-form claims.
        "factual_correctness": None,
        "hallucination_rate": None,
        "notes": (
            "factual_correctness / hallucination_rate are NOT measured offline: "
            "the extractive EchoLLM can only quote retrieved text. Run with a "
            "real LLM (OpenAICompatibleLLM + API key) to measure those."
        ),
    }


def evaluate_no_answer(engine, no_answer_qs: List[str], min_score: float,
                       llm=None) -> dict:
    """Refusal behaviour on out-of-corpus questions.

    For each question call ``engine.answer(q, top_k=5, mode='binary_rerank',
    llm=llm)`` and count it as a refusal when ``.sources == []`` (the engine's
    no-answer guard fired).  ``refusal_rate`` is the fraction refused -- higher
    is better.
    """
    top_k = 5
    mode = "binary_rerank"

    total = 0
    refused = 0
    for q in no_answer_qs:
        total += 1
        result = engine.answer(q, top_k=top_k, mode=mode, llm=llm)
        if not result.sources:
            refused += 1

    refusal_rate = (refused / total) if total else 0.0
    return {
        "refusal_rate": float(refusal_rate),
        "refused": int(refused),
        "total": int(total),
        "min_score": float(min_score),
        "top_k": top_k,
        "mode": mode,
        "llm": getattr(llm, "name", "echo") if llm is not None else "echo",
    }
