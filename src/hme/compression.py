"""Zstandard compression for stored chunk text.

Chunk text is compressed before it is written to the metadata store so the
engine can keep the original text around cheaply (development plan, Phase 3).
Zstandard gives a good ratio at a modest CPU cost and, crucially, round-trips
byte-for-byte exact.

Only :mod:`zstandard` (installed) is used here.  The class holds a reusable
compressor/decompressor pair for a given level; the module-level helpers exist
for one-off use where constructing a :class:`Compressor` would be overkill.
"""
from __future__ import annotations

import io
import threading

import zstandard as zstd


class Compressor:
    """A thin wrapper around a Zstandard compressor/decompressor.

    A single instance is bound to one compression *level*.  The underlying
    ``ZstdCompressor``/``ZstdDecompressor`` objects are **not** thread-safe (they
    carry internal working buffers), yet the engine shares one Compressor across
    concurrent query threads (each decompresses retrieved chunks).  We therefore
    keep the contexts in :class:`threading.local` storage: every thread reuses
    its own pair — thread-safe *and* still amortised, with no per-call
    allocation on the hot path.

    Decompression-bomb guard (development plan Phase-11 security).  A malicious
    or malformed blob can decompress to an enormous amount of data and exhaust
    memory.  ``max_output_bytes`` caps the absolute decompressed size and
    ``max_ratio`` caps the expansion factor relative to the input blob; either
    ``0`` means "unlimited" (the historical behaviour, so normal round-trips are
    unaffected).  When a limit would be exceeded a clear ``ValueError`` is raised
    *before* the oversized buffer is fully allocated — decompression is done via
    a bounded streaming reader that stops as soon as the cap is passed, so the
    process never materialises the bomb.
    """

    # Advertised algorithm name; stored per chunk in the metadata so a blob can
    # always be traced back to the codec that produced it.
    algorithm: str = "zstd"

    def __init__(self, level: int = 10, max_output_bytes: int = 0,
                 max_ratio: int = 0) -> None:
        # Zstandard accepts levels 1..22 (higher == smaller/slower).  We keep
        # the raw value so callers can inspect it if they wish.
        self.level = level
        # Resource limits (0 == unlimited).  Kept as plain ints so a Compressor
        # can be constructed without a Config in tests / one-off use.
        self.max_output_bytes = int(max_output_bytes or 0)
        self.max_ratio = int(max_ratio or 0)
        self._tls = threading.local()

    def _cctx(self) -> "zstd.ZstdCompressor":
        ctx = getattr(self._tls, "cctx", None)
        if ctx is None:
            ctx = self._tls.cctx = zstd.ZstdCompressor(level=self.level)
        return ctx

    def _dctx(self) -> "zstd.ZstdDecompressor":
        ctx = getattr(self._tls, "dctx", None)
        if ctx is None:
            ctx = self._tls.dctx = zstd.ZstdDecompressor()
        return ctx

    def compress(self, data: bytes) -> bytes:
        """Compress ``data`` and return the Zstandard frame as bytes."""
        return self._cctx().compress(data)

    def _output_cap(self, data: bytes):
        """Return the effective decompressed-size ceiling for ``data``.

        Combines the absolute ``max_output_bytes`` cap and the ratio-derived cap
        (``len(data) * max_ratio``); the tighter of the two applies.  Returns
        ``None`` when neither limit is set (unlimited — historical behaviour).
        """
        caps = []
        if self.max_output_bytes > 0:
            caps.append(self.max_output_bytes)
        if self.max_ratio > 0:
            caps.append(len(data) * self.max_ratio)
        return min(caps) if caps else None

    def decompress(self, data: bytes) -> bytes:
        """Decompress a Zstandard frame back to the exact original bytes.

        When a decompression-bomb limit is configured the output is bounded: if
        the frame would expand beyond the cap a ``ValueError`` is raised without
        allocating the full (potentially huge) buffer.
        """
        cap = self._output_cap(data)
        if cap is None:
            # No limits configured — original fast path, byte-for-byte exact.
            return self._dctx().decompress(data)

        # Fast reject when the frame self-reports a content size over the cap:
        # avoids even starting a decompression that we know will be refused.
        try:
            params = zstd.get_frame_parameters(data)
            content_size = params.content_size
        except zstd.ZstdError:
            content_size = None
        # zstd reports an unknown content size as UINT64_MAX; treat that as
        # "not declared" and fall through to the bounded streaming read.
        _UNKNOWN = 0xFFFFFFFFFFFFFFFF
        if content_size is not None and content_size != _UNKNOWN \
                and content_size > cap:
            raise ValueError(
                "decompression refused: frame declares %d bytes, exceeding the "
                "%d-byte limit (possible decompression bomb)"
                % (content_size, cap))

        # Bounded streaming decode: read at most cap + 1 bytes.  For frames with
        # an unknown declared size this is the only safe way to bound memory;
        # for known-size frames it double-checks the actual output.  We never
        # hold more than cap + 1 bytes, so a bomb cannot exhaust memory.
        reader = self._dctx().stream_reader(io.BytesIO(data))
        out = reader.read(cap + 1)
        if len(out) > cap:
            raise ValueError(
                "decompression refused: output exceeds the %d-byte limit "
                "(possible decompression bomb)" % cap)
        return out


def compress(data: bytes, level: int = 10) -> bytes:
    """Module-level convenience: compress ``data`` at ``level``."""
    return zstd.ZstdCompressor(level=level).compress(data)


def decompress(data: bytes) -> bytes:
    """Module-level convenience: decompress a Zstandard frame."""
    return zstd.ZstdDecompressor().decompress(data)
