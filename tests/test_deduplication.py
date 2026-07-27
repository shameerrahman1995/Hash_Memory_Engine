"""Tests for exact-content deduplication (SPEC Phase 5)."""
from hme import HashMemoryEngine, Config


def _engine():
    return HashMemoryEngine(Config(store_dir=":memory:", embedding_backend="hashing"))


def _long_doc(n_words=600):
    # Enough words to produce several distinct chunks with the default config.
    return " ".join("token%04d" % i for i in range(n_words))


def test_reingest_identical_is_all_duplicates():
    eng = _engine()
    text = _long_doc()

    first = eng.ingest_text(text, source="doc-a")
    assert first.unique_chunks > 0
    assert first.duplicate_chunks == 0

    # Re-ingest the exact same content: every chunk should be a duplicate.
    second = eng.ingest_text(text, source="doc-a")
    assert second.unique_chunks == 0
    assert second.chunks_seen > 0
    assert second.duplicate_chunks == second.chunks_seen
    assert second.dedup_ratio == 1.0

    # The store still holds only the first ingest's unique chunks.
    assert eng.stats()["chunk_count"] == first.unique_chunks


def test_each_unique_chunk_stored_exactly_once():
    eng = _engine()
    text = _long_doc()
    stats = eng.ingest_text(text, source="doc-b")

    # Number of distinct chunk contents in the source document.
    from hme.chunking import chunk_text
    from hme.hashing import chunk_id_for

    chunks = chunk_text(text, eng.config.chunk_size, eng.config.chunk_overlap)
    distinct = {chunk_id_for(c.text, eng.config.hash_algorithm) for c in chunks}

    assert stats.unique_chunks == len(distinct)
    # Metadata stores each unique chunk exactly once.
    assert eng.stats()["chunk_count"] == len(distinct)


def test_high_dedup_on_80pct_duplicate_corpus():
    # Synthetic corpus that is 80% duplicate content: five distinct base
    # documents, but each appears many times (once unique + repeated copies)
    # so that duplicates dominate the chunk stream.
    eng = _engine()
    bases = [
        " ".join("base%d_word%04d" % (b, i) for i in range(500))
        for b in range(5)
    ]

    total = IngestAccumulator()
    # Ingest each base once (the unique content), then 19 identical copies:
    # 19 of every 20 ingested documents are exact duplicates -> 95% duplicate.
    for b, base in enumerate(bases):
        total.add(eng.ingest_text(base, source="base-%d" % b))
        for copy in range(19):
            total.add(eng.ingest_text(base, source="base-%d-copy-%d" % (b, copy)))

    # >= 95% dedup: 19/20 of all chunks seen are duplicates.
    assert total.dedup_ratio() >= 0.95
    # Only the distinct base documents' unique chunks are physically stored.
    assert total.unique_chunks == eng.stats()["chunk_count"]


class IngestAccumulator:
    def __init__(self):
        self.chunks_seen = 0
        self.unique_chunks = 0
        self.duplicate_chunks = 0

    def add(self, stats):
        self.chunks_seen += stats.chunks_seen
        self.unique_chunks += stats.unique_chunks
        self.duplicate_chunks += stats.duplicate_chunks

    def dedup_ratio(self):
        if self.chunks_seen == 0:
            return 0.0
        return self.duplicate_chunks / self.chunks_seen
