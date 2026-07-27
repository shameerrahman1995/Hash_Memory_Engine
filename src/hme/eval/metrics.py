"""Information-retrieval metrics for the evaluation harness.

Pure functions operating on the BEIR data model:

    qrels : ``dict[str, dict[str, int]]``  -> ``{query_id: {doc_id: relevance}}``
    run   : ``dict[str, dict[str, float]]`` -> ``{query_id: {doc_id: score}}``

Only numpy + the standard library are used so the harness stays offline and
light.  Every metric averages over the queries that actually have at least one
relevant document in ``qrels`` (a query with no relevant doc is skipped, per
standard IR practice and the testing spec).

Ranking of a query's candidates is by score descending.  Ties are broken
deterministically by ``doc_id`` (ascending) so that results are reproducible
across machines and runs.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

__all__ = [
    "recall_at_k",
    "precision_at_k",
    "mrr",
    "ndcg_at_k",
    "evaluate_run",
]

Qrels = Dict[str, Dict[str, int]]
Run = Dict[str, Dict[str, float]]


def _ranked_doc_ids(scores: Dict[str, float]) -> List[str]:
    """Return doc ids ordered by score descending, ties broken by doc id.

    A stable, fully deterministic ordering is essential so that metric values
    do not depend on dict insertion order or platform sort behaviour.  We sort
    on ``(-score, doc_id)`` which yields score-descending with an ascending
    lexicographic tie-break.
    """
    return [doc_id for doc_id, _ in
            sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))]


def _relevant_docs(rels: Dict[str, int]) -> set:
    """Doc ids with a positive relevance grade."""
    return {doc_id for doc_id, grade in rels.items() if grade > 0}


def recall_at_k(qrels: Qrels, run: Run, k: int) -> float:
    """Mean Recall@k: (# relevant docs in top-k) / (# relevant docs).

    Queries with no relevant document are skipped.  Returns ``0.0`` when there
    are no scorable queries.
    """
    scores: List[float] = []
    for qid, rels in qrels.items():
        relevant = _relevant_docs(rels)
        if not relevant:
            continue
        ranked = _ranked_doc_ids(run.get(qid, {}))[:k]
        hits = sum(1 for doc_id in ranked if doc_id in relevant)
        scores.append(hits / len(relevant))
    return float(np.mean(scores)) if scores else 0.0


def precision_at_k(qrels: Qrels, run: Run, k: int) -> float:
    """Mean Precision@k: (# relevant docs in top-k) / k.

    Queries with no relevant document are skipped.  Returns ``0.0`` when there
    are no scorable queries.
    """
    if k <= 0:
        return 0.0
    scores: List[float] = []
    for qid, rels in qrels.items():
        relevant = _relevant_docs(rels)
        if not relevant:
            continue
        ranked = _ranked_doc_ids(run.get(qid, {}))[:k]
        hits = sum(1 for doc_id in ranked if doc_id in relevant)
        scores.append(hits / k)
    return float(np.mean(scores)) if scores else 0.0


def mrr(qrels: Qrels, run: Run, k: Optional[int] = None) -> float:
    """Mean Reciprocal Rank of the first relevant document.

    For each query the reciprocal rank is ``1 / rank`` of the first relevant
    doc (rank counted from 1); ``0`` if none is retrieved within the first
    ``k`` results (or at all when ``k`` is ``None``).  Queries with no relevant
    document are skipped.
    """
    scores: List[float] = []
    for qid, rels in qrels.items():
        relevant = _relevant_docs(rels)
        if not relevant:
            continue
        ranked = _ranked_doc_ids(run.get(qid, {}))
        if k is not None:
            ranked = ranked[:k]
        rr = 0.0
        for rank, doc_id in enumerate(ranked, start=1):
            if doc_id in relevant:
                rr = 1.0 / rank
                break
        scores.append(rr)
    return float(np.mean(scores)) if scores else 0.0


def _dcg(gains: List[float]) -> float:
    """Discounted cumulative gain for a list of graded gains (rank from 1)."""
    return float(sum(g / np.log2(rank + 1)
                     for rank, g in enumerate(gains, start=1)))


def ndcg_at_k(qrels: Qrels, run: Run, k: int) -> float:
    """Mean normalised DCG@k with graded relevance.

    The gain of a retrieved doc is its relevance grade from ``qrels`` (0 when
    absent).  The ideal DCG uses the top-k highest grades for the query.
    Queries with no relevant document are skipped.
    """
    scores: List[float] = []
    for qid, rels in qrels.items():
        relevant = _relevant_docs(rels)
        if not relevant:
            continue
        ranked = _ranked_doc_ids(run.get(qid, {}))[:k]
        gains = [float(rels.get(doc_id, 0)) for doc_id in ranked]
        dcg = _dcg(gains)

        ideal_grades = sorted((float(g) for g in rels.values() if g > 0),
                              reverse=True)[:k]
        idcg = _dcg(ideal_grades)
        scores.append(dcg / idcg if idcg > 0 else 0.0)
    return float(np.mean(scores)) if scores else 0.0


def evaluate_run(qrels: Qrels, run: Run,
                 k_values=(1, 5, 10)) -> Dict[str, float]:
    """Compute the harness's headline metric bundle.

    Returns a dict with ``Recall@<k>`` for every ``k`` in ``k_values`` plus
    ``P@1``, ``MRR`` and ``NDCG@10``.  This is the standard block reported for
    each retrieval system in the evaluation.
    """
    results: Dict[str, float] = {}
    for k in k_values:
        results[f"Recall@{k}"] = recall_at_k(qrels, run, k)
    results["P@1"] = precision_at_k(qrels, run, 1)
    results["MRR"] = mrr(qrels, run)
    results["NDCG@10"] = ndcg_at_k(qrels, run, 10)
    return results
