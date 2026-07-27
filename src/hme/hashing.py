"""Content-address hashing (development plan, Phase 4).

Chunks are identified by the hash of their *normalised* text, giving a stable
content address that is identical across machines and runs.  Two algorithms
are supported:

  * ``blake3`` (default) via the ``blake3`` package -- fast and modern.
  * ``sha256`` via the standard library ``hashlib`` -- always available.

Text is UTF-8 encoded before hashing so the digest is a pure function of the
Unicode content.  Both helpers are deterministic and free of any salting.
"""
from __future__ import annotations

import hashlib

__all__ = ["hash_content", "chunk_id_for"]


def hash_content(text: str, algorithm: str = "blake3") -> str:
    """Return the hex digest of ``text`` under the chosen ``algorithm``.

    Args:
        text: The (typically already normalised) text to hash.
        algorithm: ``"blake3"`` or ``"sha256"``.

    Returns:
        The lowercase hexadecimal digest string.

    Raises:
        ValueError: If ``algorithm`` is not supported.
    """
    data = text.encode("utf-8")

    if algorithm == "blake3":
        # Imported lazily so a missing optional wheel only bites callers that
        # actually request blake3, not those using sha256.
        from blake3 import blake3

        return blake3(data).hexdigest()
    if algorithm == "sha256":
        return hashlib.sha256(data).hexdigest()

    raise ValueError("unsupported hash algorithm: %r" % (algorithm,))


def chunk_id_for(normalised_text: str, algorithm: str = "blake3") -> str:
    """Compute the content-address chunk id for already-normalised text.

    This is a thin, intention-revealing wrapper over :func:`hash_content`:
    callers must pass text that has already been run through
    :func:`hme.normalise.normalise`, so the returned id is stable regardless
    of superficial byte differences in the original source.
    """
    return hash_content(normalised_text, algorithm=algorithm)
