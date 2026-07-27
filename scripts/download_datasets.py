#!/usr/bin/env python
"""Thin CLI over :func:`hme.eval.beir_loader.download_beir`.

Usage::

    python scripts/download_datasets.py scifact nfcorpus
    python -m scripts.download_datasets scifact

Each argument is a known BEIR name (%s) or a full ``.zip`` URL.  Datasets are
downloaded (if missing) under ``datasets/`` and the resulting folder is
printed.
"""
from __future__ import annotations

import argparse
import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_REPO_ROOT, "src")
if os.path.isdir(_SRC) and _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from hme.eval import download_beir, BEIR_URLS  # noqa: E402

__doc__ = __doc__ % ", ".join(sorted(BEIR_URLS))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Download BEIR-format datasets for the eval harness.")
    parser.add_argument("names", nargs="+",
                        help="dataset names (%s) or full .zip URLs"
                             % ", ".join(sorted(BEIR_URLS)))
    parser.add_argument("--out-dir", default=os.path.join(_REPO_ROOT, "datasets"),
                        help="parent directory to download into (default: datasets/)")
    args = parser.parse_args(argv)

    for name in args.names:
        print(f"Fetching {name!r} ...")
        folder = download_beir(name, args.out_dir)
        print(f"  -> {folder}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
