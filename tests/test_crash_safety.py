"""Crash-safety / restart-equivalence tests (offline hashing backend).

Covers the durable-store guarantees:

  * ``save()`` writes the manifest, config and both index files.
  * A saved store reopens and returns the same top search result (restart
    equivalence).
  * ``_atomic_write`` leaves no ``.tmp`` turd behind after a successful save.
  * Opening a store whose manifest declares an incompatible
    ``storage_format_version`` is refused with ``ValueError``.
"""
from __future__ import annotations

import json
import os

import pytest

from hme import Config, HashMemoryEngine


def _build_store(store_dir: str) -> HashMemoryEngine:
    engine = HashMemoryEngine(
        Config(store_dir=store_dir, embedding_backend="hashing"))
    engine.ingest_text("alpha beta gamma delta epsilon", source="a",
                       document_id="a")
    engine.ingest_text("mango papaya guava lychee durian", source="b",
                       document_id="b")
    engine.finalize()
    engine.save()
    return engine


def test_save_writes_expected_files(tmp_path):
    store = str(tmp_path)
    engine = _build_store(store)
    try:
        for name in ("manifest.json", "config.json",
                     engine.config.float_index_filename,
                     engine.config.binary_index_filename,
                     engine.config.db_filename):
            assert os.path.exists(os.path.join(store, name)), name
    finally:
        engine.close()


def test_atomic_write_leaves_no_tmp_file(tmp_path):
    store = str(tmp_path)
    engine = _build_store(store)
    try:
        engine.save()  # save again for good measure
        leftovers = [n for n in os.listdir(store) if n.endswith(".tmp")]
        assert leftovers == [], "atomic write left temp files: %s" % leftovers
    finally:
        engine.close()


def test_restart_equivalence_same_top_result(tmp_path):
    store = str(tmp_path)
    query = "alpha beta gamma"

    engine = _build_store(store)
    try:
        before = engine.search(query, top_k=3)
    finally:
        engine.close()
    assert before, "expected a result before restart"

    reopened = HashMemoryEngine.open(store)
    try:
        after = reopened.search(query, top_k=3)
    finally:
        reopened.close()

    assert after, "expected a result after restart"
    assert after[0].chunk_id == before[0].chunk_id
    assert after[0].document_id == before[0].document_id
    assert after[0].score == pytest.approx(before[0].score, abs=1e-5)


def test_bad_storage_format_version_refused(tmp_path):
    store = str(tmp_path)
    engine = _build_store(store)
    engine.close()

    man_path = os.path.join(store, "manifest.json")
    with open(man_path) as fh:
        manifest = json.load(fh)
    manifest["storage_format_version"] = 99999  # incompatible
    with open(man_path, "w") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)

    with pytest.raises(ValueError):
        HashMemoryEngine.open(store)
