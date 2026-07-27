"""Semantic embedders for the Hash Memory Engine.

Two backends are provided:

* :class:`HashingEmbedder` -- a fully deterministic, dependency-light feature
  hashing embedder used as the offline fallback.  It hashes word unigrams and
  bigrams into ``dim`` buckets with a signed accumulation, then L2-normalises.
  Determinism across processes is guaranteed by hashing token *strings* with
  ``blake3``/``hashlib`` -- never Python's builtin :func:`hash`, which is salted
  per process (``PYTHONHASHSEED``).

* :class:`SentenceTransformerEmbedder` -- an optional wrapper that lazily imports
  ``sentence_transformers`` so the engine works fully offline when the package
  (or model) is unavailable.

:func:`get_embedder` picks a backend from :class:`~hme.config.Config`.
"""
from __future__ import annotations

import hashlib
import re
from typing import List

import numpy as np

from .config import Config

try:  # blake3 is a declared dependency, but degrade gracefully just in case.
    from blake3 import blake3 as _blake3

    def _digest8(data: bytes) -> bytes:
        return _blake3(data).digest(length=8)

except Exception:  # pragma: no cover - blake3 is expected to be present.

    def _digest8(data: bytes) -> bytes:
        return hashlib.blake2b(data, digest_size=8).digest()


_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


class Embedder:
    """Base class defining the embedder contract.

    Subclasses must set ``dim`` and ``name`` and implement :meth:`embed`.
    """

    dim: int = 0
    name: str = "embedder"

    def embed(self, texts: List[str]) -> np.ndarray:
        """Embed a list of texts into an ``(n, dim)`` float32 L2-normalised matrix."""
        raise NotImplementedError

    def embed_one(self, text: str) -> np.ndarray:
        """Embed a single text into a ``(dim,)`` float32 vector."""
        return self.embed([text])[0]


class HashingEmbedder(Embedder):
    """Deterministic feature-hashing embedder (offline fallback).

    Features are word unigrams and bigrams, feature-hashed into ``dim`` buckets
    with signed accumulation, then each row is L2-normalised.  Empty text maps to
    a zero vector (no divide-by-zero).
    """

    name = "hashing"

    def __init__(self, dim: int = 384):
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = int(dim)

    def _tokens(self, text: str) -> List[str]:
        return _TOKEN_RE.findall(text.lower())

    def _features(self, text: str) -> List[str]:
        words = self._tokens(text)
        features = list(words)
        for i in range(len(words) - 1):
            features.append(words[i] + " " + words[i + 1])
        return features

    def _bucket_and_sign(self, feature: str) -> tuple:
        # Deterministic across processes: hash the feature *string* bytes.
        digest = _digest8(feature.encode("utf-8"))
        value = int.from_bytes(digest, "little", signed=False)
        bucket = value % self.dim
        sign = 1.0 if (value & (1 << 63)) == 0 else -1.0
        return bucket, sign

    def embed(self, texts: List[str]) -> np.ndarray:
        n = len(texts)
        out = np.zeros((n, self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for feature in self._features(text or ""):
                bucket, sign = self._bucket_and_sign(feature)
                out[row, bucket] += sign
        # L2-normalise each row, guarding against zero vectors.
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        out /= norms
        return out.astype(np.float32, copy=False)


class SentenceTransformerEmbedder(Embedder):
    """Optional embedder backed by ``sentence_transformers`` (lazy import)."""

    name = "sentence-transformers"

    def __init__(self, model_name: str):
        self.model_name = model_name
        try:
            from sentence_transformers import SentenceTransformer
        except Exception as exc:  # ImportError or anything else.
            raise RuntimeError(
                "sentence-transformers is not available; install it or use "
                "embedding_backend='hashing'. Underlying error: {}".format(exc)
            ) from exc
        try:
            self._model = SentenceTransformer(model_name)
        except Exception as exc:
            raise RuntimeError(
                "Failed to load sentence-transformers model {!r}: {}".format(
                    model_name, exc
                )
            ) from exc
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def embed(self, texts: List[str]) -> np.ndarray:
        vecs = self._model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        vecs = np.asarray(vecs, dtype=np.float32)
        if vecs.ndim == 1:
            vecs = vecs.reshape(1, -1)
        return vecs


def get_embedder(config: Config) -> Embedder:
    """Construct an embedder honouring ``config.embedding_backend``.

    * ``"hashing"``             -> :class:`HashingEmbedder`.
    * ``"sentence-transformers"`` -> :class:`SentenceTransformerEmbedder`
      (raises if unavailable).
    * ``"auto"``                -> try sentence-transformers, fall back to
      :class:`HashingEmbedder` on any import/load failure.
    """
    backend = config.embedding_backend

    if backend == "hashing":
        return HashingEmbedder(config.embedding_dim)

    if backend == "sentence-transformers":
        return SentenceTransformerEmbedder(config.embedding_model)

    if backend == "auto":
        try:
            return SentenceTransformerEmbedder(config.embedding_model)
        except Exception:
            return HashingEmbedder(config.embedding_dim)

    raise ValueError(
        "Unknown embedding_backend {!r}; expected 'auto', "
        "'sentence-transformers', or 'hashing'.".format(backend)
    )
