"""End-to-end tests for the evaluation runner on datasets/tiny.

All offline: hashing embedder, in-memory store.  doc-4's body text is identical
to doc-1's, so content-addressed dedup collapses it (1 duplicate chunk, 1
cross-doc collision).
"""
from __future__ import annotations

import os

import pytest

from hme import Config, HashMemoryEngine
from hme.eval.beir_loader import load_beir
from hme.eval.runner import (
    SYSTEMS,
    build_run,
    duplicate_sweep,
    evaluate,
    ingest_corpus,
    storage_model,
)

_TINY = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "datasets", "tiny",
)


@pytest.fixture()
def tiny():
    return load_beir(_TINY)


@pytest.fixture()
def engine():
    eng = HashMemoryEngine(
        Config(store_dir=":memory:", embedding_backend="hashing"))
    yield eng
    eng.close()


def test_ingest_dedup_totals(engine, tiny):
    corpus, _, _ = tiny
    totals = ingest_corpus(engine, corpus)
    assert totals["docs"] == 4
    assert totals["unique_chunks"] == 3
    assert totals["duplicate_chunks"] == 1
    # doc-4 body == doc-1 body -> the whole doc dedups into doc-1.
    assert totals["cross_doc_collisions"] == 1


def test_build_run_float_top1(engine, tiny):
    corpus, queries, _ = tiny
    ingest_corpus(engine, corpus)
    run, latencies = build_run(engine, queries, mode="float", top_k=10)
    assert len(latencies) == len(queries)

    def top1(qid):
        return max(run[qid].items(), key=lambda kv: (kv[1], kv[0]))[0]

    # q-1 -> doc-1, q-3 -> doc-3 are unambiguous lexical hits.
    # (q-2 refund/refunds is a known lexical-embedder miss; not asserted here.)
    assert top1("q-1") == "doc-1"
    assert top1("q-3") == "doc-3"


def test_evaluate_report_structure(tiny):
    corpus, queries, qrels = tiny
    config = Config(embedding_backend="hashing")
    report = evaluate(config, corpus, queries, qrels)

    assert "systems" in report
    systems = report["systems"]
    assert "A_float32" in systems
    assert "D_full" in systems
    for key in ("A_float32", "D_full"):
        for field in ("metrics", "latency", "storage"):
            assert field in systems[key]

    # Overall Recall@10 is 1.0 for the float baseline (every relevant doc found).
    assert systems["A_float32"]["metrics"]["Recall@10"] == 1.0
    # q-2 is a rank-1 lexical miss, but Recall@5 still finds all relevant docs.
    assert systems["A_float32"]["metrics"]["Recall@5"] == 1.0


def test_storage_binary_smaller_than_float(engine, tiny):
    corpus, _, _ = tiny
    totals = ingest_corpus(engine, corpus)
    by_key = {s["key"]: s for s in SYSTEMS}
    a = storage_model(engine, by_key["A_float32"], totals)
    c = storage_model(engine, by_key["C_binary"], totals)
    assert c["total_bytes"] < a["total_bytes"]


def test_duplicate_sweep_reduction_increases(tiny):
    corpus, _, _ = tiny
    config = Config(embedding_backend="hashing")
    rows = duplicate_sweep(config, corpus, fractions=(0.0, 0.8))
    by_fraction = {row["fraction"]: row for row in rows}
    assert by_fraction[0.8]["storage_reduction"] > by_fraction[0.0]["storage_reduction"]
