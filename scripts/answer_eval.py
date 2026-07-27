#!/usr/bin/env python
"""End-to-end answer + no-answer evaluation CLI (Sprint 2, Deliverable C).

Loads a BEIR-format dataset (default scifact), builds a Hash Memory Engine with
the FIXED Sprint-2 config, ingests the corpus once with an INT8 rerank store,
sets a sensible ``answer_min_score`` no-answer floor, then reports:

  * citation_correctness, groundedness, answer_rate  -- on answerable queries;
  * no_answer_refusal_rate                            -- on out-of-corpus questions.

By default it uses the offline extractive :class:`~hme.llm.EchoLLM`, so it runs
with zero external services.  Pass ``--llm openai`` (with an API key) to route
generation through :class:`~hme.llm.OpenAICompatibleLLM` instead.

IMPORTANT: the offline EchoLLM is extractive -- it can only quote retrieved
text, so it CANNOT hallucinate free-form claims.  Factual-correctness and
hallucination-rate are therefore NOT measured here; they require a real
generative LLM.  This script prints a clear note to that effect and never
fabricates those numbers.

A JSON report is written to ``results/answer_eval.json``.  stdlib + numpy + hme.

Usage:
  python scripts/answer_eval.py --dataset scifact --max-queries 100 \
      --backend sentence-transformers
  python scripts/answer_eval.py --dataset scifact --backend hashing --min-score 0.05
  python scripts/answer_eval.py --dataset scifact --llm openai \
      --openai-model gpt-4o-mini
"""
from __future__ import annotations

import argparse
import json
import os
import sys

# Make ``import hme`` work when run as ``python scripts/answer_eval.py`` from the
# repo root even without an editable install on sys.path.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_REPO_ROOT, "src")
if os.path.isdir(_SRC) and _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from hme import Config, HashMemoryEngine  # noqa: E402
from hme.eval.beir_loader import BEIR_URLS, download_beir, load_beir  # noqa: E402
from hme.eval.runner import ingest_corpus  # noqa: E402
from hme.eval.answer_eval import (  # noqa: E402
    evaluate_answers,
    evaluate_no_answer,
    no_answer_questions,
)


# ----------------------------------------------------------------- dataset load
def _resolve_dataset(name: str, download: bool):
    """Resolve a dataset spec to a (label, folder) pair, downloading if asked."""
    if name == "tiny":
        folder = os.path.join(_REPO_ROOT, "datasets", "tiny")
        if not os.path.exists(os.path.join(folder, "corpus.jsonl")):
            from hme.eval import write_tiny_dataset
            write_tiny_dataset(folder)
        return "tiny", folder

    if name in BEIR_URLS:
        folder = os.path.join(_REPO_ROOT, "datasets", name)
        if not os.path.exists(os.path.join(folder, "corpus.jsonl")):
            if download:
                print("Downloading BEIR dataset %r ..." % name)
                folder = download_beir(name, os.path.join(_REPO_ROOT, "datasets"))
            else:
                raise SystemExit(
                    "dataset %r not found at %s; pass --download to fetch it."
                    % (name, folder)
                )
        return name, folder

    folder = name
    if not os.path.exists(os.path.join(folder, "corpus.jsonl")):
        raise SystemExit("no corpus.jsonl under %r" % folder)
    return os.path.basename(os.path.normpath(folder)) or "dataset", folder


def _truncate(corpus, queries, qrels, max_queries):
    """Apply --max-queries, always keeping every doc referenced by kept qrels.

    We keep the FULL corpus (so retrieval competes against the real distractor
    documents) but trim the queries/qrels to the sample size.  Prints a WARNING
    when truncation happens.
    """
    if max_queries is not None and len(queries) > max_queries:
        kept_qids = list(queries.keys())[:max_queries]
        queries = {qid: queries[qid] for qid in kept_qids}
        qrels = {qid: qrels[qid] for qid in kept_qids if qid in qrels}
        print("WARNING: truncated queries to %d (--max-queries=%d)."
              % (len(queries), max_queries))
    return corpus, queries, qrels


# ---------------------------------------------------------------------- LLM hook
def _build_llm(args):
    """Return (llm, llm_label). ``None`` means the engine's default EchoLLM."""
    if args.llm == "openai":
        from hme.llm import OpenAICompatibleLLM
        llm = OpenAICompatibleLLM(
            model=args.openai_model,
            base_url=args.openai_base_url,
            api_key=args.openai_api_key or os.environ.get("OPENAI_API_KEY"),
        )
        return llm, "openai(%s)" % args.openai_model
    return None, "echo (offline, extractive)"


# ------------------------------------------------------------------- printing
def _render_table(headers, rows) -> str:
    cols = len(headers)
    widths = [len(str(h)) for h in headers]
    str_rows = []
    for row in rows:
        cells = [str(c) for c in row]
        str_rows.append(cells)
        for i in range(cols):
            widths[i] = max(widths[i], len(cells[i]))

    def _line(cells):
        return " | ".join(str(c).ljust(widths[i]) for i, c in enumerate(cells))

    out = [_line(headers), "-+-".join("-" * w for w in widths)]
    out.extend(_line(r) for r in str_rows)
    return "\n".join(out)


def _print_report(label, backend, llm_label, min_score, ans, noans):
    print("=" * 78)
    print("ANSWER EVAL  (Sprint 2, Deliverable C)")
    print("=" * 78)
    print("  dataset          : %s" % label)
    print("  embedding backend: %s" % backend)
    print("  LLM              : %s" % llm_label)
    print("  answer_min_score : %.3f  (no-answer guard floor)" % min_score)
    print("  mode / top_k     : binary_rerank / 5")
    print("  answerable evald : %d  (answered=%d, refused=%d)"
          % (ans["evaluated"], ans["answered"], ans["refused"]))
    print("  no-answer probes : %d  (refused=%d)"
          % (noans["total"], noans["refused"]))
    print()

    rows = [
        ["citation_correctness", "%.3f" % ans["citation_correctness"],
         "gold doc id in cited .sources (of answered)"],
        ["groundedness", "%.3f" % ans["groundedness"],
         "answer text overlaps a retrieved chunk (of answered)"],
        ["answer_rate", "%.3f" % ans["answer_rate"],
         "fraction not refused (of answerable evaluated)"],
        ["no_answer_refusal_rate", "%.3f" % noans["refusal_rate"],
         "out-of-corpus questions refused (higher = better)"],
    ]
    print(_render_table(["metric", "value", "definition"], rows))
    print()
    print("-" * 78)
    print("NOTE: factual-correctness and hallucination-rate are NOT measured by")
    print("the offline EchoLLM. It is EXTRACTIVE -- it can only quote retrieved")
    print("text, so it cannot produce or hallucinate free-form claims. To measure")
    print("those, run the SAME harness with a REAL generative LLM:")
    print("    python scripts/answer_eval.py --llm openai --openai-model <model>")
    print("(requires the 'openai' package and an API key via --openai-api-key or")
    print("the OPENAI_API_KEY environment variable). We do not fabricate those.")
    print("=" * 78)
    print()


# ----------------------------------------------------------------------- main
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="End-to-end answer + no-answer evaluation for the HME.")
    parser.add_argument("--dataset", default="scifact",
                        help="scifact | a known BEIR name (%s) | a path"
                             % ", ".join(sorted(BEIR_URLS)))
    parser.add_argument("--download", action="store_true",
                        help="download the dataset if it is a known BEIR name "
                             "and not already present")
    parser.add_argument("--backend", default="sentence-transformers",
                        choices=["hashing", "auto", "sentence-transformers"],
                        help="embedding backend (default: sentence-transformers)")
    parser.add_argument("--split", default="test",
                        help="qrels split to evaluate (default: test)")
    parser.add_argument("--max-queries", type=int, default=100,
                        help="sample this many answerable queries (default 100)")
    parser.add_argument("--min-score", type=float, default=0.25,
                        help="answer_min_score no-answer floor "
                             "(default 0.25 for ST cosine)")
    parser.add_argument("--sample", type=int, default=100,
                        help="max answerable queries to score (default 100)")
    parser.add_argument("--llm", default="echo", choices=["echo", "openai"],
                        help="answer LLM: echo (offline default) or openai")
    parser.add_argument("--openai-model", default="gpt-4o-mini",
                        help="model name when --llm openai")
    parser.add_argument("--openai-base-url", default=None,
                        help="optional OpenAI-compatible base URL")
    parser.add_argument("--openai-api-key", default=None,
                        help="API key (else uses OPENAI_API_KEY env var)")
    parser.add_argument("--out", default=None,
                        help="path for the JSON report "
                             "(default: results/answer_eval.json)")
    args = parser.parse_args(argv)

    label, folder = _resolve_dataset(args.dataset, args.download)
    print("Loading dataset %r from %s (split=%s) ..." % (label, folder, args.split))
    corpus, queries, qrels = load_beir(folder, split=args.split)
    corpus, queries, qrels = _truncate(corpus, queries, qrels, args.max_queries)
    print("Loaded %d docs, %d queries, %d qrels.\n"
          % (len(corpus), len(queries), len(qrels)))

    # FIXED Sprint-2 config: ST embedder, 256-bit codes, 100 candidates, INT8
    # rerank store; answer_min_score = the no-answer floor.
    config = Config(
        store_dir=":memory:",
        embedding_backend=args.backend,
        binary_bits=256,
        first_stage_candidates=100,
        rerank_backend="int8",
        answer_min_score=args.min_score,
    )
    engine = HashMemoryEngine(config)

    print("Ingesting corpus (%d docs) ..." % len(corpus))
    ingest = ingest_corpus(engine, corpus)
    engine.finalize()  # builds the INT8 rerank store from the ingested vectors
    print("Ingested: %d chunks seen, %d unique, %d duplicate (%.2fs).\n"
          % (ingest["chunks_seen"], ingest["unique_chunks"],
             ingest["duplicate_chunks"], ingest["seconds"]))

    llm, llm_label = _build_llm(args)

    print("Evaluating answerable queries ...")
    ans = evaluate_answers(engine, queries, qrels, min_score=args.min_score,
                           sample=args.sample, llm=llm)
    print("Evaluating out-of-corpus (no-answer) questions ...")
    no_qs = no_answer_questions()
    noans = evaluate_no_answer(engine, no_qs, min_score=args.min_score, llm=llm)

    print()
    _print_report(label, args.backend, llm_label, args.min_score, ans, noans)

    # ---- persist report ----
    results_dir = os.path.join(_REPO_ROOT, "results")
    os.makedirs(results_dir, exist_ok=True)
    out_path = args.out or os.path.join(results_dir, "answer_eval.json")
    payload = {
        "dataset": label,
        "embedding_backend": args.backend,
        "llm": llm_label,
        "answer_min_score": args.min_score,
        "num_docs": len(corpus),
        "num_queries": len(queries),
        "ingest": {k: ingest[k] for k in
                   ("docs", "chunks_seen", "unique_chunks",
                    "duplicate_chunks", "seconds")},
        "answer_eval": ans,
        "no_answer_eval": noans,
        "no_answer_questions": no_qs,
        "measured_offline_note": (
            "factual_correctness / hallucination_rate require a real generative "
            "LLM (--llm openai + API key); the offline EchoLLM is extractive and "
            "cannot measure them. Not fabricated."
        ),
    }
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print("Wrote JSON report -> %s" % out_path)

    engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
