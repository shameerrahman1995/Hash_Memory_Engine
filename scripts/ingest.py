#!/usr/bin/env python
"""Ingest a file or directory into a persistent Hash Memory Engine store.

Runnable both ways:

    python scripts/ingest.py --store DIR --path FILE_OR_DIR
    python -m scripts.ingest --store DIR --path FILE_OR_DIR
"""
from __future__ import annotations

import argparse
import os
import sys


def _bootstrap_path() -> None:
    """Ensure ``import hme`` works when run as ``python scripts/ingest.py``."""
    here = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(here)
    src = os.path.join(repo_root, "src")
    if os.path.isdir(src) and src not in sys.path:
        sys.path.insert(0, src)


_bootstrap_path()

from hme import Config, HashMemoryEngine  # noqa: E402


def _fmt_bytes(n: int) -> str:
    n = float(n)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024.0 or unit == "GiB":
            return f"{n:,.1f} {unit}" if unit != "B" else f"{int(n):,} B"
        n /= 1024.0
    return f"{n:.1f} GiB"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Ingest text into a persistent Hash Memory Engine store.",
    )
    p.add_argument("--store", required=True, help="Persistent store directory.")
    p.add_argument(
        "--path", required=True, help="File or directory of .txt/.md to ingest."
    )
    p.add_argument("--chunk-size", type=int, default=None, help="Words per chunk.")
    p.add_argument(
        "--chunk-overlap", type=int, default=None, help="Words of overlap between chunks."
    )
    p.add_argument(
        "--compression-level", type=int, default=None, help="Zstandard level (1..22)."
    )
    p.add_argument(
        "--backend",
        default="hashing",
        choices=["hashing", "sentence-transformers", "auto"],
        help="Embedding backend (default: hashing, fully offline).",
    )
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    cfg = Config(store_dir=args.store, embedding_backend=args.backend)
    if args.chunk_size is not None:
        cfg.chunk_size = args.chunk_size
    if args.chunk_overlap is not None:
        cfg.chunk_overlap = args.chunk_overlap
    if args.compression_level is not None:
        cfg.compression_level = args.compression_level

    engine = HashMemoryEngine(cfg)
    try:
        stats = engine.ingest(args.path)
        engine.save()
    finally:
        engine.close()

    ratio = 0.0
    if stats.compressed_text_bytes:
        ratio = stats.raw_text_bytes / stats.compressed_text_bytes

    print("Ingest complete.")
    print(f"  store            : {os.path.abspath(args.store)}")
    print(f"  source           : {args.path}")
    print(f"  backend          : {args.backend}")
    print("  ---")
    print(f"  documents        : {stats.documents}")
    print(f"  chunks seen      : {stats.chunks_seen}")
    print(f"  unique chunks    : {stats.unique_chunks}")
    print(f"  duplicate chunks : {stats.duplicate_chunks}")
    print(f"  dedup ratio      : {stats.dedup_ratio:.3f}")
    print(f"  raw text bytes   : {_fmt_bytes(stats.raw_text_bytes)}")
    print(f"  compressed bytes : {_fmt_bytes(stats.compressed_text_bytes)}")
    print(f"  compression ratio: {ratio:.2f}x")
    print(f"  seconds          : {stats.seconds:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
