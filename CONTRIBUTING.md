# Contributing to the Hash Memory Engine

Thanks for your interest in improving the Hash Memory Engine (HME) — a
compressed, content-addressed memory engine for RAG and LLM applications.
Contributions of all kinds are welcome: bug fixes, new encoders, storage
backends, framework adapters, benchmark datasets, and documentation.

## Getting started

```bash
git clone https://github.com/shameerrahman1995/Hash_Memory_Engine.git
cd Hash_Memory_Engine
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # core + pytest
# optional extras:
pip install -e ".[embeddings]"   # sentence-transformers (real semantic quality)
pip install -e ".[faiss]"        # faiss-cpu (ANN backend for scale)
```

Everything runs **fully offline** by default (deterministic hashing embedder +
pure-numpy indexes), so you can develop and test without any downloads.

## Running the tests

```bash
python -m pytest            # the whole suite must stay green
```

New behaviour needs a test. The suite is deterministic and offline — please keep
it that way (use `Config(embedding_backend="hashing")` and `store_dir=":memory:"`
or `tmp_path`).

## Reproducing the benchmarks

```bash
python scripts/evaluate.py --dataset tiny --sweep                 # offline sanity
python scripts/evaluate.py --dataset scifact --download --backend sentence-transformers
python scripts/quantization_experiment.py --dataset scifact       # rerank-quantisation study
python scripts/generalization.py --datasets scifact,nfcorpus,arguana
python scripts/scale_test.py --sizes 1000,10000,100000            # scale sweep
python scripts/verify.py --store <dir>                            # store integrity
```

Datasets are **not** committed — `scripts/download_datasets.py <name>` fetches
BEIR sets on demand. Only the tiny sample under `datasets/tiny/` ships with the repo.

## Development guidelines

- **Style:** match the surrounding code — clear names, module docstrings, and
  comments that explain *why*. Python 3.9-compatible; use
  `from __future__ import annotations` so `list[X]` works on 3.9.
- **Dependencies:** the core must stay lightweight (numpy + blake3 + zstandard).
  Heavier libraries (sentence-transformers, faiss, openai) are **optional** and
  must be lazily imported so importing `hme` never requires them.
- **Interfaces:** the module contracts are documented in `SPEC.md` (engine) and
  the `docs/` folder. If you change a stored format, bump the relevant version in
  `hme/config.py` (`STORAGE_FORMAT_VERSION`, etc.) so old stores are detected.
- **Honesty in benchmarks:** never hand-tune per dataset before reporting; report
  real measured numbers and mark any emulated/projected figures as such.

## Submitting changes

1. Fork the repo and create a feature branch (`git checkout -b my-feature`).
2. Make your change with tests; run `python -m pytest` and (for behaviour that
   touches storage) `python scripts/verify.py`.
3. Open a pull request describing *what* changed and *why*, with before/after
   numbers if it affects quality, storage, or latency.

## Good first contributions

- New binary-code methods (learned projections, LSH) in `hme/binary_codes.py`.
- Additional storage backends (PostgreSQL, RocksDB, object storage) behind the
  `MetadataStore` interface.
- Framework adapters (`adapters/`) with end-to-end validation.
- New benchmark datasets and a public comparison table.
- Wiring `Config.ann_backend="faiss"` through the pipeline by default.

By contributing you agree that your contributions are licensed under the
project's [Apache License 2.0](LICENSE).
