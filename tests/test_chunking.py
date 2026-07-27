"""Tests for word-based sliding-window chunking (SPEC Phase 3)."""
import pytest

from hme.chunking import chunk_text


def test_short_text_single_chunk():
    chunks = chunk_text("just a few words here", chunk_size=120, overlap=20)
    assert len(chunks) == 1
    assert chunks[0].position == 0
    assert chunks[0].start == 0
    assert chunks[0].end == 5


def test_empty_text_single_chunk():
    chunks = chunk_text("", chunk_size=10, overlap=2)
    assert len(chunks) == 1
    assert chunks[0].text == ""
    assert chunks[0].start == 0
    assert chunks[0].end == 0


def test_overlap_correctness():
    # 30 distinct words -> multiple windows with a known overlap.
    words = ["w%02d" % i for i in range(30)]
    text = " ".join(words)
    chunk_size = 10
    overlap = 3
    chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
    assert len(chunks) > 1

    for prev, cur in zip(chunks, chunks[1:]):
        prev_words = prev.text.split()
        cur_words = cur.text.split()
        # The last `overlap` words of the previous chunk must equal the
        # first `overlap` words of the current chunk (full windows).
        if len(prev_words) == chunk_size:
            assert prev_words[-overlap:] == cur_words[:overlap]
        # Step size in word offsets is chunk_size - overlap.
        assert cur.start - prev.start == chunk_size - overlap


def test_positions_monotonic_and_offsets_ordered():
    words = ["word%03d" % i for i in range(100)]
    text = " ".join(words)
    chunks = chunk_text(text, chunk_size=20, overlap=5)
    positions = [c.position for c in chunks]
    assert positions == list(range(len(chunks)))  # 0,1,2,... monotonic
    starts = [c.start for c in chunks]
    assert starts == sorted(starts)
    for c in chunks:
        assert c.start < c.end
        assert c.end <= len(words)


def test_last_chunk_reaches_end():
    words = ["t%d" % i for i in range(55)]
    text = " ".join(words)
    chunks = chunk_text(text, chunk_size=20, overlap=5)
    assert chunks[-1].end == len(words)


def test_overlap_equal_to_chunk_size_raises():
    with pytest.raises(ValueError):
        chunk_text("a b c d e", chunk_size=5, overlap=5)


def test_overlap_greater_than_chunk_size_raises():
    with pytest.raises(ValueError):
        chunk_text("a b c d e", chunk_size=5, overlap=6)
