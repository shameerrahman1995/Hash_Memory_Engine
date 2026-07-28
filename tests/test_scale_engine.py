"""Regression tests for the Sprint 3 scale/reliability engine additions:
bulk ingestion, thread-safe concurrent search, and float-vector freeing.
"""
from __future__ import annotations

import threading

from hme import HashMemoryEngine, Config


def _engine(**kw):
    cfg = Config(store_dir=":memory:", embedding_backend="hashing", **kw)
    return HashMemoryEngine(cfg)


def _docs(n, dup_last=False):
    # Repeat the needle so it dominates the lexical hashing-embedder vector and
    # the correct doc is reliably retrievable (avoids feature-hash collisions).
    for i in range(n):
        yield (f"d{i}", None, (f"needle{i} " * 8) + f"document {i} content body")
    if dup_last:
        yield ("ddup", None, ("needle0 " * 8) + "document 0 content body")


def _probe_hit_rate(engine, ids, mode="binary_rerank"):
    """Fraction of probes whose exact needle doc is retrieved in the top-5."""
    hits = 0
    for i in ids:
        res = engine.search(f"needle{i}", top_k=5, mode=mode)
        if any(r.document_id == f"d{i}" for r in res):
            hits += 1
    return hits / len(ids)


def test_bulk_ingest_dedups_and_counts():
    e = _engine()
    stats = e.ingest_documents(_docs(500, dup_last=True), batch_size=128)
    assert stats.documents == 501
    assert stats.duplicate_chunks == 1            # the repeated body collapsed
    assert stats.unique_chunks == 500
    assert e.stats()["chunk_count"] == 500


def test_bulk_ingest_retrieval_works():
    e = _engine(rerank_backend="int8")
    e.ingest_documents(_docs(800), batch_size=256)
    e.finalize()
    # Robust to occasional hashing-embedder collisions: most probes must hit.
    assert _probe_hit_rate(e, range(0, 800, 40)) >= 0.9


def test_free_float_after_quantize_reclaims_and_still_retrieves():
    keep = _engine(rerank_backend="int8", free_float_after_quantize=False)
    keep.ingest_documents(_docs(600), batch_size=200)
    keep.finalize()
    assert keep.stats()["float_index_bytes"] > 0

    freed = _engine(rerank_backend="int8", free_float_after_quantize=True)
    freed.ingest_documents(_docs(600), batch_size=200)
    freed.finalize()
    s = freed.stats()
    assert s["float_index_bytes"] == 0                     # vectors reclaimed
    assert s["semantic_index_bytes"] == s["binary_index_bytes"] + s["rerank_store_bytes"]
    # binary_rerank still works without the float vectors
    assert _probe_hit_rate(freed, range(0, 600, 30)) >= 0.9


def test_concurrent_writes_are_safe_and_idempotent():
    # Many agents writing concurrently must not corrupt the indexes, and
    # identical content written by all of them must dedup to one physical chunk
    # with a reference per writer (multi-agent shared-memory scenario).
    e = _engine(rerank_backend="int8")
    same = "shared consensus fact: the meeting is at noon on tuesday"
    errors = []

    def agent_write(a):
        try:
            # each agent also writes a unique finding, plus the shared one
            e.ingest_text(f"agent {a} unique finding number {a}", source=f"u{a}",
                          document_id=f"u{a}")
            e.ingest_text(same, source=f"agent{a}", document_id=f"agent{a}")
        except Exception as exc:  # pragma: no cover
            errors.append(repr(exc))

    threads = [threading.Thread(target=agent_write, args=(a,)) for a in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    e.finalize()

    from hme.hashing import chunk_id_for
    from hme.normalise import normalise
    cid = chunk_id_for(normalise(same))
    assert errors == []
    assert e.metadata.chunk_refcount(cid) == 12          # one ref per agent
    assert e.stats()["chunk_count"] == 13                # 12 unique + 1 shared
    assert e.verify()["ok"] is True                      # indexes stay consistent


def test_concurrent_search_is_thread_safe():
    e = _engine(rerank_backend="int8")
    e.ingest_documents(_docs(2000), batch_size=500)
    e.finalize()

    errors = []

    def worker():
        try:
            for i in range(150):
                e.search(f"needle{(i * 13) % 2000}", top_k=5, mode="binary_rerank")
        except Exception as exc:  # pragma: no cover - failure path
            errors.append(repr(exc))

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
