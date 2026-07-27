"""Integrity-verification tests (offline hashing backend).

A healthy store must pass ``verify()``.  Then, for each corruption we can inject
directly through the metadata SQLite connection, ``verify()`` must DETECT it in
the matching problem category.  Each corruption test builds its OWN fresh engine
so the tests are independent.
"""
from __future__ import annotations

from hme import Config, HashMemoryEngine
from hme.chunking import chunk_text
from hme.hashing import chunk_id_for
from hme.normalise import normalise


def _healthy_engine() -> HashMemoryEngine:
    """A small, healthy in-memory store with a couple of distinct documents."""
    engine = HashMemoryEngine(
        Config(store_dir=":memory:", embedding_backend="hashing"))
    engine.ingest_text("alpha beta gamma delta epsilon zeta", source="A",
                       document_id="A")
    engine.ingest_text("one two three four five six seven eight", source="B",
                       document_id="B")
    engine.finalize()
    return engine


def _some_chunk_id(engine: HashMemoryEngine) -> str:
    return next(iter(engine.metadata.all_chunk_ids()))


def test_healthy_store_verifies_ok():
    engine = _healthy_engine()
    report = engine.verify()
    assert report["ok"] is True, report["problems"]
    assert report["counts"]["chunks"] >= 2
    assert report["counts"]["blobs"] == report["counts"]["chunks"]


def test_missing_blob_detected():
    engine = _healthy_engine()
    cid = _some_chunk_id(engine)

    # Drop the blob row but leave the chunk row in place.
    with engine.metadata._lock:
        engine.metadata._conn.execute(
            "DELETE FROM blobs WHERE chunk_id = ?", (cid,))
        engine.metadata._conn.commit()

    report = engine.verify()
    assert report["ok"] is False
    assert cid in report["problems"]["missing_blobs"]


def test_orphan_blob_detected():
    engine = _healthy_engine()

    # Insert a blob whose chunk_id has no chunk row.
    with engine.metadata._lock:
        engine.metadata._conn.execute(
            "INSERT INTO blobs (chunk_id, data) VALUES (?, ?)",
            ("ORPHAN_BLOB_ID", b"\x00\x01\x02"))
        engine.metadata._conn.commit()

    report = engine.verify()
    assert report["ok"] is False
    assert "ORPHAN_BLOB_ID" in report["problems"]["orphan_blobs"]


def test_ref_to_missing_chunk_detected():
    engine = _healthy_engine()

    # A document_chunks reference pointing at a non-existent chunk.
    with engine.metadata._lock:
        engine.metadata._conn.execute(
            "INSERT INTO document_chunks (document_id, chunk_id) VALUES (?, ?)",
            ("A", "MISSING_CHUNK_ID"))
        engine.metadata._conn.commit()

    report = engine.verify()
    assert report["ok"] is False
    assert "MISSING_CHUNK_ID" in report["problems"]["refs_to_missing_chunks"]


def test_hash_mismatch_detected():
    engine = _healthy_engine()
    cid = _some_chunk_id(engine)
    record = engine.metadata.get_chunk(cid)

    # Replace the blob bytes with a DIFFERENT text, stored using the same
    # compression scheme the chunk claims, so it decompresses cleanly but no
    # longer hashes to its id.
    tampered_text = "totally different tampered content that is not the original"
    if record.compression_algorithm == "none":
        new_blob = tampered_text.encode("utf-8")
    else:
        new_blob = engine.compressor.compress(tampered_text.encode("utf-8"))

    with engine.metadata._lock:
        engine.metadata._conn.execute(
            "UPDATE blobs SET data = ? WHERE chunk_id = ?", (new_blob, cid))
        engine.metadata._conn.commit()

    # Sanity: the tampered text really is not the original content.
    got = engine.metadata.get_text(cid, engine.compressor)
    assert got == tampered_text
    assert chunk_id_for(normalise(got), engine.config.hash_algorithm) != cid

    report = engine.verify()
    assert report["ok"] is False
    assert cid in report["problems"]["hash_mismatches"]
