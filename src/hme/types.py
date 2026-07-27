"""Shared data types passed between the engine's layers.

These are deliberately plain dataclasses so every module (built independently)
agrees on the exact shape of the data crossing its boundary.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Chunk:
    """A unit of text produced by the chunker (before hashing/dedup)."""
    text: str                 # normalised chunk text
    position: int             # 0-based index of the chunk within its document
    start: int                # start word offset within the document
    end: int                  # end word offset within the document


@dataclass
class ChunkRecord:
    """A stored, deduplicated chunk as tracked in the metadata store."""
    chunk_id: str             # hash of normalised text (content address)
    document_id: str
    source: str               # file path or logical source name
    title: str
    position: int
    start: int
    end: int
    original_size: int        # bytes of the raw (utf-8) text
    compressed_size: int      # bytes actually stored
    compression_algorithm: str
    compression_level: int
    normalisation_version: str
    hash_algorithm: str
    vector_row: int           # row index of this chunk in the vector/index matrices
    created_at: str


@dataclass
class RetrievalResult:
    """One retrieved chunk returned to the caller / LLM."""
    chunk_id: str
    text: str                 # decompressed original text
    source: str
    title: str
    position: int
    score: float              # higher == better (cosine for float/rerank)
    document_id: str


@dataclass
class IngestStats:
    documents: int = 0
    chunks_seen: int = 0          # total chunks produced across all docs
    unique_chunks: int = 0        # chunks actually stored
    duplicate_chunks: int = 0     # chunks skipped as exact duplicates
    raw_text_bytes: int = 0       # sum of original sizes of UNIQUE chunks
    compressed_text_bytes: int = 0
    seconds: float = 0.0

    @property
    def dedup_ratio(self) -> float:
        if self.chunks_seen == 0:
            return 0.0
        return self.duplicate_chunks / self.chunks_seen


@dataclass
class AnswerResult:
    answer: str
    sources: list = field(default_factory=list)   # list[str] source names
    chunk_ids: list = field(default_factory=list)
    scores: list = field(default_factory=list)
    retrieval_seconds: float = 0.0
    generation_seconds: float = 0.0
