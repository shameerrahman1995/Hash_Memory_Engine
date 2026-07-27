"""Tests for content-address hashing (SPEC Phase 4)."""
import re

import pytest

from hme.hashing import hash_content, chunk_id_for


HEX_RE = re.compile(r"^[0-9a-f]+$")


def test_same_text_same_id():
    text = "the quick brown fox"
    assert hash_content(text) == hash_content(text)
    assert chunk_id_for(text) == chunk_id_for(text)


def test_different_text_different_id():
    assert hash_content("alpha") != hash_content("beta")
    assert chunk_id_for("alpha") != chunk_id_for("beta")


def test_blake3_differs_from_sha256():
    text = "identical input, different algorithms"
    b3 = hash_content(text, algorithm="blake3")
    sha = hash_content(text, algorithm="sha256")
    assert b3 != sha


def test_hex_string_output():
    for algo in ("blake3", "sha256"):
        digest = hash_content("some content", algorithm=algo)
        assert isinstance(digest, str)
        assert HEX_RE.match(digest), "digest must be lowercase hex"
    # sha256 is exactly 64 hex chars.
    assert len(hash_content("x", algorithm="sha256")) == 64


def test_chunk_id_matches_hash_content():
    text = "normalised chunk text"
    assert chunk_id_for(text, algorithm="blake3") == hash_content(text, algorithm="blake3")


def test_unsupported_algorithm_raises():
    with pytest.raises(ValueError):
        hash_content("x", algorithm="md5")
