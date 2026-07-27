"""Configuration for the Hash Memory Engine.

A single dataclass holds every tunable knob so that experiments (the whole
point of this project, per the development plan) are reproducible and the
active configuration can be serialised alongside an index.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field
from typing import Optional
import json


# Bumped whenever the deterministic normalisation rules change.  The value is
# stored per chunk so that a hash can always be traced back to the rules that
# produced it (development plan, Phase 2).
NORMALISATION_VERSION = "1.0"

# On-disk storage-format version.  A saved store records this in its manifest;
# opening a store written by an incompatible format version is refused rather
# than silently mis-reading it (development plan Phase-9 versioning).
STORAGE_FORMAT_VERSION = 1
CHUNKING_VERSION = 1
BINARY_METHOD_VERSION = "sign-v1"


@dataclass
class Config:
    # --- content identity -------------------------------------------------
    hash_algorithm: str = "blake3"            # "blake3" | "sha256"
    normalisation_version: str = NORMALISATION_VERSION

    # --- chunking ---------------------------------------------------------
    # Word-based chunking keeps the MVP deterministic and dependency-free.
    chunk_size: int = 120                     # words per chunk
    chunk_overlap: int = 20                   # words of overlap between chunks

    # --- compression ------------------------------------------------------
    compression_algorithm: str = "zstd"
    compression_level: int = 10               # Zstandard level (1..22)
    min_compress_size: int = 64               # store <this raw (Risk 3 mitigation)

    # --- semantic encoding ------------------------------------------------
    # If sentence-transformers + the model are available it is used; otherwise
    # the deterministic HashingEmbedder fallback keeps the engine fully offline.
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 384                  # fallback dim; overridden by real model
    embedding_backend: str = "auto"           # "auto" | "sentence-transformers" | "hashing"

    # --- binary semantic codes -------------------------------------------
    binary_method: str = "sign"               # "sign" | "random-projection"
    binary_bits: int = 256                    # bits per code (multiple of 8)

    # --- retrieval --------------------------------------------------------
    # Two-stage retrieval defaults (development plan, Phase 6).
    default_mode: str = "binary_rerank"       # float | binary | binary_rerank
    first_stage_candidates: int = 100         # binary shortlist size
    top_k: int = 5

    # --- reranking backend (Sprint 1: compact rerank vectors) -------------
    # How the second-stage rerank vectors are stored.  "float" keeps full
    # float32 (largest, exact); the quantised backends trade a little accuracy
    # for a much smaller rerank footprint so the FULL engine can hit the
    # storage target without dropping the rerank quality benefit.
    rerank_backend: str = "float"             # float | float16 | int8 | pq
    pq_m: int = 48                            # PQ sub-quantisers (dim must divide by m)
    # When a quantised rerank backend is used, drop the full float32 vectors
    # after finalize() builds the compact store.  This realises the memory win
    # (e.g. ~1.5 GB at 1M chunks) but disables exact "float" mode search — the
    # two-stage "binary_rerank" path (the default) is unaffected.
    free_float_after_quantize: bool = False

    # --- answer generation ------------------------------------------------
    # If the best retrieved similarity is below this threshold the engine
    # refuses instead of answering from a loosely-related chunk (plan Phase 8
    # "missing-answer" behaviour).  0.0 disables the guard.  Applies to
    # similarity-scored modes (float / binary_rerank), not raw Hamming.
    answer_min_score: float = 0.0
    refusal_message: str = (
        "The available documents do not contain enough information to answer "
        "this question."
    )

    # --- ANN backend (scale) ---------------------------------------------
    # "numpy" is the exact, dependency-free default.  "faiss" opportunistically
    # accelerates float search at scale (falls back to numpy if faiss is absent).
    ann_backend: str = "numpy"                # numpy | faiss

    # --- security / resource limits --------------------------------------
    # Guardrails against malicious or malformed input (0 == unlimited).
    max_file_bytes: int = 50 * 1024 * 1024        # reject files larger than this
    max_document_chars: int = 5 * 1024 * 1024     # reject over-large single documents
    max_query_chars: int = 8192                   # reject over-long queries
    max_decompressed_bytes: int = 32 * 1024 * 1024  # decompression-bomb ceiling per blob
    max_decompression_ratio: int = 1000           # blob expand-ratio ceiling

    # --- storage ----------------------------------------------------------
    store_dir: str = "./hme_store"            # where db + indexes live
    db_filename: str = "metadata.sqlite"
    float_index_filename: str = "float.index.npz"
    binary_index_filename: str = "binary.index.npz"

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> "Config":
        return cls(**json.loads(text))

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        known = {f: d[f] for f in cls.__dataclass_fields__ if f in d}
        return cls(**known)


def default_config() -> Config:
    return Config()
