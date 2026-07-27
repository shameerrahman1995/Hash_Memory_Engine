"""Deterministic text normalisation (development plan, Phase 2).

Normalisation happens *before* hashing so that trivially different byte
sequences (Windows vs. Unix newlines, trailing whitespace, extra blank
lines) collapse to the same content address.  The rules below are
intentionally conservative: they touch only whitespace/line structure and
never alter the semantic content of the text (no lowercasing, no punctuation
stripping) so that the decompressed original remains faithful.

The critical invariant is *idempotency*: ``normalise(normalise(x)) ==
normalise(x)``.  Every rule here is a fixed point on its own output, which is
what makes the resulting hashes stable and reproducible.
"""
from __future__ import annotations

from .config import NORMALISATION_VERSION

# Re-exported so callers can ``from hme.normalise import NORMALISATION_VERSION``
# without also importing config (SPEC: normalise.py re-exports the version).
__all__ = ["NORMALISATION_VERSION", "normalise"]


def normalise(text: str, version: str = NORMALISATION_VERSION) -> str:
    """Return a canonical form of ``text`` for hashing and storage.

    Rules (Phase 2), applied deterministically:
      * Convert CRLF and lone CR line endings to LF.
      * Strip trailing whitespace from every line.
      * Collapse runs of more than one blank line to a single blank line.
      * Strip leading and trailing blank lines.

    The input is a ``str`` (already valid Unicode), so no explicit UTF-8
    decoding is required.  ``version`` is accepted for forward compatibility;
    only the current rule set is implemented, and unknown versions fall
    through to it.

    Must satisfy ``normalise(normalise(x)) == normalise(x)``.
    """
    # 1. Canonicalise line endings: CRLF -> LF first, then any remaining
    #    lone CR -> LF.  Order matters so a CRLF is not turned into "\n\n".
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # 2. Strip trailing whitespace on each line.  A line that was only
    #    whitespace becomes empty, which feeds the blank-line collapse below.
    lines = [line.rstrip() for line in text.split("\n")]

    # 3. Collapse runs of >1 blank line to a single blank line.
    collapsed: list[str] = []
    previous_blank = False
    for line in lines:
        is_blank = line == ""
        if is_blank and previous_blank:
            # Skip consecutive blank lines beyond the first.
            continue
        collapsed.append(line)
        previous_blank = is_blank

    # 4. Strip leading/trailing blank lines.
    while collapsed and collapsed[0] == "":
        collapsed.pop(0)
    while collapsed and collapsed[-1] == "":
        collapsed.pop()

    return "\n".join(collapsed)
