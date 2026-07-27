"""Tests for zstd compression and stored sizes (SPEC Phase 3)."""
from hme.compression import Compressor, compress, decompress
from hme import HashMemoryEngine, Config


def test_round_trip_byte_exact():
    c = Compressor(level=10)
    samples = [
        b"",
        b"hello world",
        b"a" * 10000,
        bytes(range(256)) * 40,
        "unicode: éè中文 \U0001F600".encode("utf-8"),
        b"\x00\x01\x02\xff\xfe" * 500,
    ]
    for data in samples:
        assert c.decompress(c.compress(data)) == data


def test_module_level_helpers_round_trip():
    data = b"module-level round trip payload " * 100
    assert decompress(compress(data, level=7)) == data


def test_ratio_gt_one_on_repetitive_text():
    c = Compressor(level=10)
    data = ("the quick brown fox jumps over the lazy dog. " * 2000).encode("utf-8")
    compressed = c.compress(data)
    ratio = len(data) / len(compressed)
    assert ratio > 1.0
    # Highly repetitive text should compress substantially.
    assert ratio > 5.0


def test_compressed_size_recorded_in_metadata():
    eng = HashMemoryEngine(Config(store_dir=":memory:", embedding_backend="hashing"))
    # Repetitive, large chunk so it is well above min_compress_size and
    # genuinely compressible.
    text = ("repeat this phrase many times over and over " * 400)
    stats = eng.ingest_text(text, source="compressible")

    assert stats.unique_chunks > 0
    assert stats.compressed_text_bytes > 0

    # Every stored record must carry a positive compressed_size, and the
    # summed metadata should match the ingest stats.
    total_compressed = 0
    total_raw = 0
    for rec in eng.metadata.iter_chunks():
        assert rec.compressed_size > 0
        assert rec.original_size > 0
        assert rec.compression_algorithm == "zstd"
        total_compressed += rec.compressed_size
        total_raw += rec.original_size

    assert total_compressed == stats.compressed_text_bytes
    assert total_raw == stats.raw_text_bytes
    # Repetitive chunk text should compress to smaller than raw.
    assert total_compressed < total_raw

    store_stats = eng.stats()
    assert store_stats["compressed_text_bytes"] == total_compressed
