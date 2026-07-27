"""Reference-counted deletion + compaction tests (offline hashing backend).

These exercise the Phase-9 deletion semantics of the Hash Memory Engine:

  * Content addressing: a chunk shared by N documents survives until the last
    referencing document is deleted.
  * ``delete_document`` garbage-collects only truly-orphaned chunks (and their
    blobs), and ``verify()`` stays healthy afterwards.
  * ``next_vector_row`` is monotonic — a row id freed by GC is never reused.
  * ``compact()`` physically shrinks the numpy indexes after a delete.
"""
from __future__ import annotations

from hme import Config, HashMemoryEngine
from hme.chunking import chunk_text
from hme.hashing import chunk_id_for
from hme.normalise import normalise


def _engine() -> HashMemoryEngine:
    # In-memory store, deterministic hashing embedder -> fully offline.
    return HashMemoryEngine(Config(store_dir=":memory:", embedding_backend="hashing"))


def _only_chunk_id(engine: HashMemoryEngine, body: str) -> str:
    """The chunk id a single-chunk body will produce under this config."""
    chunks = chunk_text(body, engine.config.chunk_size, engine.config.chunk_overlap)
    assert len(chunks) == 1, "test body must be a single chunk"
    return chunk_id_for(normalise(chunks[0].text), engine.config.hash_algorithm)


def test_shared_chunk_survives_until_last_document_deleted():
    engine = _engine()
    body = "alpha beta gamma delta epsilon"

    engine.ingest_text(body, source="A", document_id="A")
    engine.ingest_text(body, source="B", document_id="B")
    engine.finalize()

    cid = _only_chunk_id(engine, body)

    # Exactly one physical chunk, referenced by both documents.
    assert engine.metadata.count_chunks() == 1
    assert engine.metadata.chunk_refcount(cid) == 2

    # Delete A -> shared chunk must survive, refcount drops to 1.
    report = engine.delete_document("A")
    assert report["orphan_chunks_removed"] == 0
    assert engine.metadata.has_chunk(cid) is True
    assert engine.metadata.chunk_refcount(cid) == 1
    assert engine.metadata.count_chunks() == 1

    # Search still finds the content via B.
    results = engine.search("alpha beta gamma", top_k=3)
    assert any(r.chunk_id == cid for r in results)

    # Delete B -> last owner gone, chunk is garbage-collected.
    report = engine.delete_document("B")
    assert report["orphan_chunks_removed"] == 1
    assert engine.metadata.has_chunk(cid) is False
    assert engine.metadata.count_chunks() == 0
    assert engine.metadata.chunk_refcount(cid) == 0


def test_unique_chunk_deletion_removes_blob_and_stays_verified():
    engine = _engine()
    body = "unique content one two three four five six"

    engine.ingest_text(body, source="U", document_id="U")
    engine.finalize()
    cid = _only_chunk_id(engine, body)

    assert engine.metadata.has_chunk(cid) is True
    assert engine.metadata.get_blob(cid) is not None
    assert engine.verify()["ok"] is True

    engine.delete_document("U")
    engine.compact()

    # Chunk and its blob are both gone.
    assert engine.metadata.has_chunk(cid) is False
    assert engine.metadata.get_blob(cid) is None

    # The store is still internally consistent after delete + compact.
    report = engine.verify()
    assert report["ok"] is True, report["problems"]
    assert report["counts"]["chunks"] == 0
    assert report["counts"]["blobs"] == 0


def test_next_vector_row_is_monotonic_no_row_reuse():
    engine = _engine()

    engine.ingest_text("first document body words here alpha", source="D1",
                       document_id="D1")
    engine.ingest_text("second document body words here beta", source="D2",
                       document_id="D2")
    engine.finalize()

    high_water = engine.metadata.next_vector_row()
    assert high_water >= 2

    # Delete everything and compact away the freed rows.
    for doc_id in list(engine.metadata.document_ids()):
        engine.delete_document(doc_id)
    engine.compact()
    assert engine.metadata.count_chunks() == 0

    # The counter must NOT have gone backwards after GC.
    assert engine.metadata.next_vector_row() == high_water

    # A newly ingested chunk gets a row id strictly higher than any used before.
    engine.ingest_text("brand new content zeta eta theta", source="D3",
                       document_id="D3")
    engine.finalize()

    new_cid = _only_chunk_id(engine, "brand new content zeta eta theta")
    new_record = engine.metadata.get_chunk(new_cid)
    assert new_record is not None
    assert new_record.vector_row >= high_water
    assert engine.metadata.next_vector_row() > high_water

    # Retrieval returns the right (new) document, proving no stale row aliasing.
    results = engine.search("brand new content zeta", top_k=3)
    assert results, "expected a retrieval result for the new document"
    assert results[0].chunk_id == new_cid
    assert results[0].document_id == "D3"


def test_compact_shrinks_indexes_after_delete():
    engine = _engine()

    # Two documents with distinct single chunks -> two index rows.
    engine.ingest_text("aardvark content one two three four", source="X",
                       document_id="X")
    engine.ingest_text("zebra content five six seven eight", source="Y",
                       document_id="Y")
    engine.finalize()

    float_before = engine.float_index.size
    binary_before = engine.binary_index.size
    assert float_before == 2
    assert binary_before == 2

    # Deleting one unique document orphans exactly one chunk.
    engine.delete_document("X")

    # Rows are only tombstoned in metadata until compact(); the numpy indexes
    # still physically hold both rows.
    assert engine.float_index.size == float_before
    assert engine.binary_index.size == binary_before

    result = engine.compact()
    assert result["float_rows_removed"] == 1
    assert result["binary_rows_removed"] == 1
    assert engine.float_index.size == float_before - 1
    assert engine.binary_index.size == binary_before - 1

    # And retrieval still works for the survivor.
    results = engine.search("zebra content five", top_k=3)
    assert results and results[0].document_id == "Y"
