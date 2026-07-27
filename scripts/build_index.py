#!/usr/bin/env python
"""Rebuild and re-save the indexes for a persistent store, then print stats.

The float/binary indexes are held in memory and persisted as ``.npz`` files;
this script opens a store (which loads them), re-saves them, and prints the
current index + storage statistics.

Runnable both ways:

    python scripts/build_index.py --store DIR
    python -m scripts.build_index --store DIR
"""
from __future__ import annotations

import argparse
import os
import sys


def _bootstrap_path() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(here)
    src = os.path.join(repo_root, "src")
    if os.path.isdir(src) and src not in sys.path:
        sys.path.insert(0, src)


_bootstrap_path()

from hme import HashMemoryEngine  # noqa: E402


def _fmt_bytes(n: int) -> str:
    n = float(n)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024.0 or unit == "GiB":
            return f"{n:,.1f} {unit}" if unit != "B" else f"{int(n):,} B"
        n /= 1024.0
    return f"{n:.1f} GiB"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Rebuild/save indexes for a store and print index stats.",
    )
    p.add_argument("--store", required=True, help="Persistent store directory.")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    if not os.path.isdir(args.store):
        print(f"error: store directory not found: {args.store}", file=sys.stderr)
        return 2

    engine = HashMemoryEngine.open(args.store)
    try:
        engine.save()
        s = engine.stats()
    finally:
        engine.close()

    print(f"Indexes rebuilt and saved for: {os.path.abspath(args.store)}")
    print("-" * 60)
    print(f"  chunk count          : {s.get('chunk_count', 0):,}")
    print(f"  embedder             : {s.get('embedder')}")
    print(f"  embedding dim        : {s.get('embedding_dim')}")
    print(f"  binary bits          : {s.get('binary_bits')}")
    print("  ---")
    print(f"  raw text bytes       : {_fmt_bytes(s.get('raw_text_bytes', 0))}")
    print(f"  compressed text bytes: {_fmt_bytes(s.get('compressed_text_bytes', 0))}")
    print(f"  metadata bytes       : {_fmt_bytes(s.get('metadata_bytes', 0))}")
    print(f"  float index bytes    : {_fmt_bytes(s.get('float_index_bytes', 0))}")
    print(f"  binary index bytes   : {_fmt_bytes(s.get('binary_index_bytes', 0))}")
    print(f"  total system bytes   : {_fmt_bytes(s.get('total_system_bytes', 0))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
