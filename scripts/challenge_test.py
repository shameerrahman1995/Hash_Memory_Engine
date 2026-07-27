"""Run the hard-semantic challenge set (Sprint 2, Deliverable B).

Runs :func:`hme.eval.challenge.run_challenge` for each available embedder
backend (``hashing`` and, when installed, ``sentence-transformers``) across the
three retrieval modes (``float`` / ``binary`` / ``binary_rerank`` with an int8
rerank store), prints a per-backend category x mode accuracy table (plus an
overall row), and writes ``results/challenge.json``.

Usage:
  python scripts/challenge_test.py --backend all
  python scripts/challenge_test.py --backend hashing
  python scripts/challenge_test.py --backend sentence-transformers

sentence-transformers is skipped with a note if it (or its model) is not
available, so the script always runs offline via the hashing backend.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(_REPO_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))

from hme.eval.challenge import CATEGORIES, challenge_set, run_challenge

_MODES = ["float", "binary", "binary_rerank"]


def _st_available() -> bool:
    """True when a sentence-transformers model can actually be constructed."""
    try:
        from hme.config import Config
        from hme.embeddings import SentenceTransformerEmbedder

        SentenceTransformerEmbedder(Config().embedding_model)
        return True
    except Exception:
        return False


def _run_backend(backend: str, binary_bits: int) -> dict:
    """Return ``{mode: run_challenge(...)}`` for one backend."""
    return {mode: run_challenge(backend, mode, binary_bits=binary_bits)
            for mode in _MODES}


def _print_table(backend: str, results: dict) -> None:
    print("\n" + "=" * 74)
    print("CHALLENGE ACCURACY — backend: %s   (rows=category, cols=mode)" % backend)
    print("=" * 74)
    header = "%-16s" % "category"
    for mode in _MODES:
        header += " | %-13s" % mode
    print(header)
    print("-" * len(header))

    for cat in CATEGORIES:
        line = "%-16s" % cat
        for mode in _MODES:
            per_cat = results[mode]["per_category"]
            val = per_cat.get(cat)
            line += " | %-13s" % ("%.2f" % val if val is not None else "—")
        print(line)

    print("-" * len(header))
    overall = "%-16s" % "OVERALL"
    for mode in _MODES:
        overall += " | %-13s" % ("%.2f" % results[mode]["overall"])
    print(overall)
    n = results[_MODES[0]]["n"]
    print("(%d items total)" % n)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Hard-semantic challenge set runner.")
    parser.add_argument(
        "--backend", default="all",
        choices=["all", "hashing", "sentence-transformers"],
        help="which embedder backend(s) to evaluate",
    )
    parser.add_argument("--binary-bits", type=int, default=256)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    if args.backend == "all":
        wanted = ["hashing", "sentence-transformers"]
    else:
        wanted = [args.backend]

    print("Challenge set: %d items across %d categories."
          % (len(challenge_set()), len(CATEGORIES)))

    report: dict = {"binary_bits": args.binary_bits, "modes": _MODES, "backends": {}}
    skipped: list = []

    for backend in wanted:
        if backend == "sentence-transformers" and not _st_available():
            note = ("sentence-transformers backend skipped: the package or the "
                    "model %r is not available in this environment."
                    % __import__("hme").config.Config().embedding_model)
            print("\nNOTE: " + note)
            skipped.append({"backend": backend, "reason": note})
            continue

        results = _run_backend(backend, args.binary_bits)
        _print_table(backend, results)
        report["backends"][backend] = {
            mode: {
                "overall": results[mode]["overall"],
                "per_category": results[mode]["per_category"],
                "n": results[mode]["n"],
                "detail": results[mode]["detail"],
            }
            for mode in _MODES
        }

    if skipped:
        report["skipped"] = skipped

    out = args.out or os.path.join(_REPO_ROOT, "results", "challenge.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print("\nWrote report -> %s" % out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
