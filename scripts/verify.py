#!/usr/bin/env python
"""Verify the integrity of a persistent Hash Memory Engine store.

Runnable both ways:

    python scripts/verify.py --store DIR [--json] [--compact]
    python -m scripts.verify --store DIR

Opens the store, runs ``engine.verify()`` (optionally ``compact()`` first) and
prints a readable report of every integrity problem category with counts and a
few example ids.  Exits 0 when the store is healthy, 1 when problems are found,
2 on a usage/environment error.
"""
from __future__ import annotations

import argparse
import json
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


# Human-readable one-liners for each problem category returned by verify().
_PROBLEM_HELP = {
    "missing_blobs": "chunks whose compressed blob is missing",
    "orphan_blobs": "blobs with no corresponding chunk row",
    "refs_to_missing_docs": "document_chunks refs to non-existent documents",
    "refs_to_missing_chunks": "document_chunks refs to non-existent chunks",
    "unreferenced_chunks": "chunks not referenced by any document",
    "chunks_missing_from_index": "chunk rows absent from the vector index",
    "index_rows_missing_metadata": "index rows with no chunk metadata",
    "hash_mismatches": "chunks whose text no longer hashes to their id",
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Verify integrity of a Hash Memory Engine store.",
    )
    p.add_argument("--store", required=True, help="Persistent store directory.")
    p.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Print the raw report dict as JSON instead of a readable report.",
    )
    p.add_argument(
        "--compact",
        action="store_true",
        help="Run engine.compact() before verifying.",
    )
    return p


def _print_report(report: dict, examples: int = 5) -> None:
    counts = report.get("counts", {})
    problems = report.get("problems", {})

    print("Hash Memory Engine — store integrity report")
    print("=" * 78)
    print(
        "counts: documents=%d  chunks=%d  blobs=%d"
        % (
            counts.get("documents", 0),
            counts.get("chunks", 0),
            counts.get("blobs", 0),
        )
    )
    print("-" * 78)

    for name in _PROBLEM_HELP:
        ids = problems.get(name, [])
        n = len(ids)
        marker = "OK  " if n == 0 else "FAIL"
        line = "[%s] %-28s %6d   (%s)" % (marker, name, n, _PROBLEM_HELP[name])
        print(line)
        if n:
            shown = ids[:examples]
            more = "" if n <= examples else "  … (+%d more)" % (n - examples)
            print("        e.g. %s%s" % (", ".join(str(i) for i in shown), more))

    # Any problem category present in the report but not in our help map.
    for name, ids in problems.items():
        if name not in _PROBLEM_HELP and ids:
            print("[FAIL] %-28s %6d" % (name, len(ids)))
            print("        e.g. %s" % ", ".join(str(i) for i in ids[:examples]))

    print("-" * 78)
    print("VERDICT: %s" % ("STORE OK" if report.get("ok") else "PROBLEMS FOUND"))


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    if not os.path.isdir(args.store):
        print("error: store directory not found: %s" % args.store, file=sys.stderr)
        return 2

    try:
        engine = HashMemoryEngine.open(args.store)
    except Exception as exc:  # includes bad manifest / config
        print("error: could not open store: %s" % exc, file=sys.stderr)
        return 2

    try:
        if args.compact:
            engine.compact()
        report = engine.verify()
    finally:
        engine.close()

    if args.as_json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        _print_report(report)

    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
