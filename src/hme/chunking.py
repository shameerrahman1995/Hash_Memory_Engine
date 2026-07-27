"""Word-based sliding-window chunking (development plan, Phase 3).

Chunking is kept word-based (rather than token- or character-based) so the
MVP stays deterministic and free of tokenizer dependencies.  A document is
split on whitespace into words, then windows of ``chunk_size`` words are
emitted, stepping forward by ``chunk_size - overlap`` words each time so that
adjacent chunks share ``overlap`` words of context.

``start``/``end`` are recorded as *word* offsets into the whitespace-split
word list (half-open: ``[start, end)``), and ``position`` is the 0-based
window index.  Each chunk's text is passed through :func:`normalise` so that
identical content chunks hash identically downstream.
"""
from __future__ import annotations

from .types import Chunk
from .normalise import normalise

__all__ = ["chunk_text"]


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[Chunk]:
    """Split ``text`` into overlapping word windows.

    Args:
        text: Raw document text.
        chunk_size: Number of words per window (must be >= 1).
        overlap: Number of words shared between consecutive windows; must be
            strictly less than ``chunk_size``.

    Returns:
        A list of :class:`Chunk` in document order.  Empty or short text
        yields a single chunk (which may itself be empty after
        normalisation).

    Raises:
        ValueError: If ``overlap >= chunk_size`` or ``chunk_size < 1``.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    if overlap < 0:
        raise ValueError("overlap must be >= 0")
    if overlap >= chunk_size:
        raise ValueError(
            "overlap (%d) must be < chunk_size (%d)" % (overlap, chunk_size)
        )

    # Split on any run of whitespace; drops empty tokens automatically.
    words = text.split()

    # Empty/short text -> a single window covering everything.  This keeps
    # the "at least one chunk per document" invariant the pipeline relies on.
    if len(words) <= chunk_size:
        return [
            Chunk(
                text=normalise(" ".join(words)),
                position=0,
                start=0,
                end=len(words),
            )
        ]

    step = chunk_size - overlap  # guaranteed >= 1 by the checks above
    chunks: list[Chunk] = []
    position = 0
    start = 0
    n = len(words)

    while start < n:
        end = min(start + chunk_size, n)
        chunks.append(
            Chunk(
                text=normalise(" ".join(words[start:end])),
                position=position,
                start=start,
                end=end,
            )
        )
        # Stop once this window reached the end; without this guard the final
        # (overlap-only) window would be re-emitted for every remaining step.
        if end == n:
            break
        position += 1
        start += step

    return chunks
