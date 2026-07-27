"""Reliability tests: restart equivalence + compression/hash integrity."""
from __future__ import annotations

import os

import pytest

import hme
from hme import Config, HashMemoryEngine
from hme.eval.beir_loader import load_beir
from hme.eval.runner import ingest_corpus, reliability_check
from hme.hashing import chunk_id_for
from hme.normalise import normalise

_TINY = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "datasets", "tiny",
)


@pytest.fixture()
def tiny():
    return load_beir(_TINY)


def test_reliability_check(tmp_path, tiny):
    corpus, queries, _ = tiny
    config = Config(embedding_backend="hashing")
    result = reliability_check(config, corpus, queries, str(tmp_path))
    assert result["restart_equivalent"] is True
    assert result["integrity_ok"] is True
    assert result["checked"] > 0


def test_hash_integrity_on_disk(tmp_path):
    """Every stored chunk decompresses to text whose BLAKE3 == its chunk id."""
    corpus, _, _ = load_beir(_TINY)
    engine = HashMemoryEngine(
        Config(store_dir=str(tmp_path), embedding_backend="hashing"))
    ingest_corpus(engine, corpus)
    engine.save()

    algorithm = engine.config.hash_algorithm
    checked = 0
    for record in engine.metadata.iter_chunks():
        text = engine.metadata.get_text(record.chunk_id, engine.compressor)
        recomputed = chunk_id_for(normalise(text), algorithm)
        assert recomputed == record.chunk_id
        checked += 1
    assert checked > 0
    engine.close()
