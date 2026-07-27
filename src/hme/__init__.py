"""Hash Memory Engine — a compressed, content-addressed memory layer for RAG/LLM apps.

Store knowledge once, retrieve it efficiently, and use it with any LLM.
"""
from __future__ import annotations

from .config import Config, default_config, NORMALISATION_VERSION
from .types import (
    Chunk,
    ChunkRecord,
    RetrievalResult,
    IngestStats,
    AnswerResult,
)
from .pipeline import HashMemoryEngine

__version__ = "0.1.0"

__all__ = [
    "HashMemoryEngine",
    "Config",
    "default_config",
    "NORMALISATION_VERSION",
    "Chunk",
    "ChunkRecord",
    "RetrievalResult",
    "IngestStats",
    "AnswerResult",
    "__version__",
]
