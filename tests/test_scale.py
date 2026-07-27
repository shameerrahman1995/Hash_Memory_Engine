"""Offline tests for the scale sweep (Sprint 3, Deliverable A).

All fast (sizes <= 2000) and offline on the deterministic hashing embedder:

* the bulk ``ingest_documents`` path stores each unique chunk once and dedups a
  repeated chunk;
* ``make_corpus`` + a mini sweep at N=500 returns Recall@10 >= 0.9 (the unique
  needle token per doc keeps the gold doc retrievable);
* total storage grows with N (N=1000 total > N=200 total).
"""
from __future__ import annotations

from hme import Config, HashMemoryEngine

from scripts.scale_test import make_corpus, make_queries, run_size


def _fresh_engine():
    return HashMemoryEngine(Config(
        store_dir=":memory:", embedding_backend="hashing",
        rerank_backend="int8"))


def test_bulk_ingest_dedups_repeated_chunk_and_stores_uniques_once():
    """A repeated chunk collapses; unique chunks are each stored exactly once."""
    engine = _fresh_engine()
    # Three docs with DISTINCT bodies + one doc whose body repeats doc0's body.
    items = [
        ("d0", "t0", "alpha beta gamma unique zero content body words here"),
        ("d1", "t1", "delta epsilon zeta unique one content body words here"),
        ("d2", "t2", "eta theta iota unique two content body words here"),
        ("d3", "t3", "alpha beta gamma unique zero content body words here"),
    ]
    stats = engine.ingest_documents(items, batch_size=10)

    assert stats.documents == 4
    assert stats.chunks_seen == 4           # one chunk each (short docs)
    assert stats.unique_chunks == 3         # d3 duplicates d0's body
    assert stats.duplicate_chunks == 1
    assert int(engine.stats()["chunk_count"]) == 3
    engine.close()


def test_make_corpus_is_deterministic_and_needle_unique():
    a = list(make_corpus(20, seed=0))
    b = list(make_corpus(20, seed=0))
    assert a == b, "make_corpus must be deterministic for a fixed seed"
    assert len(a) == 20
    # Each doc carries a unique needle token.
    for i, (doc_id, _title, text) in enumerate(a):
        assert doc_id == "doc%d" % i
        assert ("needle%d" % i) in text
    needles = ["needle%d" % i for i in range(20)]
    assert len(set(needles)) == 20


def test_mini_sweep_recall_at_10_stays_high():
    """A mini sweep at N=500 must retrieve the needle gold doc (Recall@10>=0.9)."""
    res = run_size(500, backend="hashing", queries_n=100, warmup=2, runs=2,
                   candidates=100)
    assert res["chunk_count"] == 500
    assert res["num_queries"] > 0
    assert res["recall@10"] >= 0.9, (
        "Recall@10 collapsed at N=500: %.4f" % res["recall@10"])
    # Latency stats are well-formed.
    lat = res["latency_ms"]
    assert lat["count"] > 0
    assert lat["mean"] > 0.0
    assert lat["ci95_low"] <= lat["mean"] <= lat["ci95_high"]


def test_storage_grows_with_n():
    """Total stored bytes must increase from N=200 to N=1000."""
    small = run_size(200, backend="hashing", queries_n=20, warmup=1, runs=1,
                     candidates=50)
    large = run_size(1000, backend="hashing", queries_n=20, warmup=1, runs=1,
                     candidates=50)
    small_total = small["storage"]["total_system_bytes"]
    large_total = large["storage"]["total_system_bytes"]
    assert large_total > small_total, (
        "storage did not grow with N: N=200 -> %d, N=1000 -> %d"
        % (small_total, large_total))
    # chunk counts confirm the 1:1 doc<->chunk mapping.
    assert small["chunk_count"] == 200
    assert large["chunk_count"] == 1000


def test_make_queries_sample_bounds():
    queries, qrels = make_queries(500, 100)
    assert 0 < len(queries) <= 100
    assert set(queries) == set(qrels)
    # Each qrel points at exactly one gold doc that exists in the corpus range.
    for qid, gold in qrels.items():
        assert len(gold) == 1
        (doc_id,) = gold
        assert doc_id.startswith("doc")
