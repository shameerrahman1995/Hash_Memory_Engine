#!/usr/bin/env python
"""Query a persistent Hash Memory Engine store.

Runnable both ways:

    python scripts/query.py --store DIR --query "..." --top-k 5 --mode binary_rerank
    python -m scripts.query --store DIR --query "..."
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
from hme.llm import EchoLLM  # noqa: E402


def _preview(text: str, n: int = 120) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Query a persistent Hash Memory Engine store.",
    )
    p.add_argument("--store", required=True, help="Persistent store directory.")
    p.add_argument("--query", required=True, help="Query string.")
    p.add_argument("--top-k", type=int, default=5, help="Number of results (default 5).")
    p.add_argument(
        "--mode",
        default="binary_rerank",
        choices=["float", "binary", "binary_rerank"],
        help="Retrieval mode (default binary_rerank).",
    )
    p.add_argument(
        "--answer",
        action="store_true",
        help="Also print an offline EchoLLM answer grounded in the results.",
    )
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    if not os.path.isdir(args.store):
        print(f"error: store directory not found: {args.store}", file=sys.stderr)
        return 2

    engine = HashMemoryEngine.open(args.store)
    try:
        results = engine.search(args.query, top_k=args.top_k, mode=args.mode)

        print(f'Query: "{args.query}"')
        print(f"Mode : {args.mode}   top_k={args.top_k}")
        print("-" * 78)
        if not results:
            print("(no results)")
        for i, r in enumerate(results, start=1):
            print(f"[{i:>2}] score={r.score:+.4f}  source={r.source}")
            print(f"     {_preview(r.text)}")

        if args.answer:
            ans = engine.answer(
                args.query, top_k=args.top_k, mode=args.mode, llm=EchoLLM()
            )
            print("-" * 78)
            print("Answer (offline EchoLLM):")
            for line in ans.answer.splitlines():
                print(f"  {line}")
            print(
                f"  [retrieval {ans.retrieval_seconds * 1e3:.1f} ms, "
                f"generation {ans.generation_seconds * 1e3:.1f} ms]"
            )
    finally:
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
