"""Permanent golden regression test (plan Phase 12).

These thresholds currently hold on datasets/tiny with the offline hashing
embedder.  They are deliberately phrased as guards: if a future change to the
engine, the eval runner, or the metrics drops any of them, the build MUST fail
so the regression is caught before it ships.  Do NOT relax a threshold to make
the build green -- investigate the regression instead.

Golden invariants asserted here:
  * float-mode retrieval finds every relevant doc within the top 5 and top 10
    (Recall@5 == Recall@10 == 1.0),
  * content-addressed exact dedup collapses the 4-doc corpus (doc-4 body ==
    doc-1 body) to exactly 3 unique chunks / 1 duplicate,
  * compression/hash integrity holds after a save+reopen cycle.
"""
from __future__ import annotations

import os

from hme import Config, HashMemoryEngine
from hme.eval.beir_loader import load_beir
from hme.eval.runner import ingest_corpus, reliability_check

_TINY = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "datasets", "tiny",
)


def test_golden_float_recall():
    from hme.eval.runner import build_run
    from hme.eval.metrics import recall_at_k

    corpus, queries, qrels = load_beir(_TINY)
    engine = HashMemoryEngine(
        Config(store_dir=":memory:", embedding_backend="hashing"))
    ingest_corpus(engine, corpus)
    run, _ = build_run(engine, queries, mode="float", top_k=10)
    assert recall_at_k(qrels, run, 5) >= 1.0
    assert recall_at_k(qrels, run, 10) >= 1.0
    engine.close()


def test_golden_exact_dedup():
    corpus, _, _ = load_beir(_TINY)
    engine = HashMemoryEngine(
        Config(store_dir=":memory:", embedding_backend="hashing"))
    totals = ingest_corpus(engine, corpus)
    assert totals["unique_chunks"] == 3
    assert totals["duplicate_chunks"] == 1
    engine.close()


def test_golden_integrity(tmp_path):
    corpus, queries, _ = load_beir(_TINY)
    config = Config(embedding_backend="hashing")
    result = reliability_check(config, corpus, queries, str(tmp_path))
    assert result["integrity_ok"] is True
