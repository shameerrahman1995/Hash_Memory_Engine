"""Evaluation harness for the Hash Memory Engine.

Offline, dependency-light (numpy + stdlib) tooling to load BEIR-format
datasets, compute standard IR metrics, synthesise duplicate/semantic fixtures,
and capture the benchmark environment.
"""
from __future__ import annotations

from .answer_eval import (
    evaluate_answers,
    evaluate_no_answer,
    no_answer_questions,
)
from .beir_loader import BEIR_URLS, download_beir, load_beir
from .challenge import CATEGORIES, challenge_set, run_challenge
from .datasets import (
    add_duplicates,
    load_jsonl,
    make_near_duplicates,
    semantic_pairs,
    write_tiny_dataset,
)
from .environment import capture_environment, rss_bytes
from .metrics import (
    evaluate_run,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from .runner import (
    SYSTEMS,
    build_run,
    duplicate_sweep,
    evaluate,
    ingest_corpus,
    reliability_check,
    storage_model,
)

__all__ = [
    # beir_loader
    "load_beir",
    "download_beir",
    "BEIR_URLS",
    # challenge (Sprint 2, Deliverable B)
    "challenge_set",
    "run_challenge",
    "CATEGORIES",
    # answer_eval (Sprint 2, Deliverable C)
    "no_answer_questions",
    "evaluate_answers",
    "evaluate_no_answer",
    # metrics
    "recall_at_k",
    "precision_at_k",
    "mrr",
    "ndcg_at_k",
    "evaluate_run",
    # datasets
    "load_jsonl",
    "add_duplicates",
    "make_near_duplicates",
    "semantic_pairs",
    "write_tiny_dataset",
    # environment
    "capture_environment",
    "rss_bytes",
    # runner
    "ingest_corpus",
    "build_run",
    "SYSTEMS",
    "storage_model",
    "evaluate",
    "duplicate_sweep",
    "reliability_check",
]
