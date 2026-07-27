#!/usr/bin/env python
"""Evaluation CLI for the Hash Memory Engine.

Loads a BEIR-format dataset, runs the plan's four systems (A-D) through the
evaluation runner, and prints the plan's results tables plus a final PASS/FAIL
decision against plan section 22.  A JSON report and a markdown report are
written under ``results/``.

Runnable both as ``python scripts/evaluate.py ...`` (from the repo root) and as
``python -m scripts.evaluate ...``.

Only stdlib + numpy + hme are used; all tables are formatted as aligned plain
text with no extra dependencies.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

# Make ``import hme`` work when run as ``python scripts/evaluate.py`` from the
# repo root even without an editable install on sys.path.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_REPO_ROOT, "src")
if os.path.isdir(_SRC) and _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from hme import Config  # noqa: E402
from hme.eval import (  # noqa: E402
    load_beir,
    download_beir,
    BEIR_URLS,
    evaluate,
    duplicate_sweep,
    reliability_check,
)


# --------------------------------------------------------------------------- IO
def _human_bytes(n) -> str:
    """Human-readable byte size (SI-ish binary units)."""
    if n is None:
        return "n/a"
    n = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024.0:
            return f"{n:,.1f} {unit}" if unit != "B" else f"{int(n):,} B"
        n /= 1024.0
    return f"{n:,.1f} PB"


def _fmt_num(x, places: int = 4) -> str:
    try:
        return f"{float(x):.{places}f}"
    except (TypeError, ValueError):
        return str(x)


def _render_table(headers, rows) -> str:
    """Render a list of rows as an aligned plain-text table with a header rule."""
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


# ----------------------------------------------------------------- dataset load
def _resolve_dataset(name: str, download: bool):
    """Resolve a dataset spec to a (label, folder) pair, downloading if asked.

    * ``tiny``               -> ``datasets/tiny``
    * a known BEIR name      -> ``datasets/<name>`` (downloaded if --download)
    * anything else          -> treated as a filesystem path
    """
    if name == "tiny":
        folder = os.path.join(_REPO_ROOT, "datasets", "tiny")
        if not os.path.exists(os.path.join(folder, "corpus.jsonl")):
            from hme.eval import write_tiny_dataset
            write_tiny_dataset(folder)
        return "tiny", folder

    if name in BEIR_URLS:
        folder = os.path.join(_REPO_ROOT, "datasets", name)
        present = os.path.exists(os.path.join(folder, "corpus.jsonl"))
        if not present:
            if download:
                print(f"Downloading BEIR dataset {name!r} ...")
                folder = download_beir(name, os.path.join(_REPO_ROOT, "datasets"))
            else:
                raise SystemExit(
                    f"dataset {name!r} not found at {folder}; pass --download "
                    f"to fetch it from the UKP mirror."
                )
        return name, folder

    # Otherwise a path.
    folder = name
    if not os.path.exists(os.path.join(folder, "corpus.jsonl")):
        raise SystemExit(f"no corpus.jsonl under {folder!r}")
    return os.path.basename(os.path.normpath(folder)) or "dataset", folder


def _truncate(corpus, queries, qrels, max_docs, max_queries):
    """Apply --max-queries / --max-docs, keeping recall well-defined.

    When docs are truncated we always KEEP every doc referenced by the kept
    queries' qrels, so recall stays meaningful.  Prints a WARNING whenever
    truncation actually happens.
    """
    if max_queries is not None and len(queries) > max_queries:
        kept_qids = list(queries.keys())[:max_queries]
        queries = {qid: queries[qid] for qid in kept_qids}
        qrels = {qid: qrels[qid] for qid in kept_qids if qid in qrels}
        print(f"WARNING: truncated queries to {len(queries)} "
              f"(--max-queries={max_queries}).")

    if max_docs is not None and len(corpus) > max_docs:
        # Documents referenced by the surviving qrels MUST be kept.
        must_keep = set()
        for rels in qrels.values():
            must_keep.update(rels.keys())
        kept = dict()
        for doc_id in must_keep:
            if doc_id in corpus:
                kept[doc_id] = corpus[doc_id]
        for doc_id, doc in corpus.items():
            if len(kept) >= max_docs and doc_id not in kept:
                if len(kept) >= max_docs:
                    break
            if doc_id not in kept:
                kept[doc_id] = doc
            if len(kept) >= max_docs and len(kept) >= len(must_keep):
                # Stop once we hit the cap (but relevant docs are already in).
                if len(kept) >= max_docs:
                    break
        corpus = kept
        print(f"WARNING: truncated corpus to {len(corpus)} docs "
              f"(--max-docs={max_docs}); all qrels-referenced docs retained.")

    return corpus, queries, qrels


# ------------------------------------------------------------------- printing
def _print_environment(env):
    print("=" * 78)
    print("ENVIRONMENT")
    print("=" * 78)
    ram = env.get("total_ram_bytes")
    print(f"  CPU        : {env.get('cpu_model')}  ({env.get('cpu_cores')} cores)")
    print(f"  RAM        : {_human_bytes(ram) if ram else 'unknown'}")
    print(f"  OS         : {env.get('os')}")
    print(f"  Python     : {env.get('python')}")
    print(f"  numpy      : {env.get('numpy')}   blake3: {env.get('blake3')}   "
          f"zstandard: {env.get('zstandard')}")
    eng = env.get("engine") or {}
    print(f"  Embedder   : {eng.get('embedder')}  dim={eng.get('embedding_dim')}  "
          f"binary_bits={eng.get('binary_bits')}  chunk_size={eng.get('chunk_size')}")
    print()


def _pass_fail(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def _print_results_table(report):
    """The plan section 20 headline table: Standard RAG (A) vs Full HME (D)."""
    A = report["systems"]["A_float32"]
    D = report["systems"]["D_full"]
    tc = report["targets_check"]
    ing = report["ingest"]

    def diff_pct(a, b):
        if a == 0:
            return "n/a"
        return f"{(b - a) / a * 100:+.1f}%"

    rows = []
    # Total storage
    a_tot = A["storage"]["total_bytes"]
    d_tot = D["storage"]["total_bytes"]
    rows.append([
        "Total storage", _human_bytes(a_tot), _human_bytes(d_tot),
        f"{(1 - d_tot / max(a_tot, 1)) * 100:.1f}% smaller",
        _pass_fail(tc["storage_pass"]),
    ])
    # Quality metrics
    for metric in ("Recall@1", "Recall@5", "Recall@10", "MRR", "NDCG@10"):
        a = A["metrics"][metric]
        d = D["metrics"][metric]
        if metric == "Recall@10":
            pf = _pass_fail(tc["quality_pass"])
        else:
            pf = "-"
        rows.append([metric, _fmt_num(a), _fmt_num(d), diff_pct(a, d), pf])
    # Latency
    rows.append([
        "Avg latency (ms)",
        _fmt_num(A["latency"]["mean"] * 1e3, 3),
        _fmt_num(D["latency"]["mean"] * 1e3, 3),
        diff_pct(A["latency"]["mean"], D["latency"]["mean"]),
        _pass_fail(tc["D_faster_than_A"]),
    ])
    rows.append([
        "p95 latency (ms)",
        _fmt_num(A["latency"]["p95"] * 1e3, 3),
        _fmt_num(D["latency"]["p95"] * 1e3, 3),
        diff_pct(A["latency"]["p95"], D["latency"]["p95"]),
        "-",
    ])
    rows.append([
        "QPS",
        _fmt_num(A["latency"]["qps"], 1),
        _fmt_num(D["latency"]["qps"], 1),
        diff_pct(A["latency"]["qps"], D["latency"]["qps"]),
        "-",
    ])
    rows.append([
        "Ingest time (s)", _fmt_num(ing["seconds"], 3),
        _fmt_num(ing["seconds"], 3), "shared ingest", "-",
    ])
    rows.append([
        "Duplicate elimination",
        f"{ing['duplicate_chunks']} dup chunks",
        f"{ing['cross_doc_collisions']} cross-doc collisions",
        f"{ing['unique_chunks']}/{ing['chunks_seen']} unique",
        "-",
    ])

    print("=" * 78)
    print("RESULTS TABLE  (plan section 20)")
    print("=" * 78)
    print(_render_table(
        ["Metric", "Standard RAG (A)", "Hash Memory Engine (D)",
         "Difference", "Pass/Fail"],
        rows,
    ))
    print()


def _print_per_system(report):
    rows = []
    for key in ("A_float32", "B_int8", "C_binary", "D_full"):
        s = report["systems"][key]
        m = s["metrics"]
        lat = s["latency"]
        st = s["storage"]
        rows.append([
            key, s["mode"],
            _fmt_num(m["Recall@1"]), _fmt_num(m["Recall@5"]),
            _fmt_num(m["Recall@10"]), _fmt_num(m["MRR"]),
            _fmt_num(m["NDCG@10"]),
            _fmt_num(lat["p50"] * 1e3, 2), _fmt_num(lat["p95"] * 1e3, 2),
            _fmt_num(lat["p99"] * 1e3, 2), _fmt_num(lat["qps"], 1),
            _human_bytes(st["total_bytes"]),
            f"{s['storage_reduction_vs_A'] * 100:.1f}%",
        ])
    print("=" * 78)
    print("PER-SYSTEM DETAIL")
    print("=" * 78)
    print(_render_table(
        ["System", "mode", "R@1", "R@5", "R@10", "MRR", "NDCG@10",
         "p50ms", "p95ms", "p99ms", "QPS", "Total", "vsA"],
        rows,
    ))
    print()
    # Storage components + emulation notes.
    comp_rows = []
    for key in ("A_float32", "B_int8", "C_binary", "D_full"):
        st = report["systems"][key]["storage"]
        comp_rows.append([
            key, _human_bytes(st["text_bytes"]), _human_bytes(st["index_bytes"]),
            _human_bytes(st["metadata_bytes"]), _human_bytes(st["total_bytes"]),
            "yes" if st["emulated"] else "no",
        ])
    print("STORAGE COMPONENTS (honest model; see notes)")
    print(_render_table(
        ["System", "text", "index", "metadata", "total", "emulated?"],
        comp_rows,
    ))
    for key in ("A_float32", "B_int8", "C_binary", "D_full"):
        note = report["systems"][key]["storage"]["notes"]
        print(f"  - {key}: {note}")
    print()


def _print_sweep(sweep):
    print("=" * 78)
    print("DUPLICATE SWEEP  (exact-dedup benefit; plan Phase 4)")
    print("=" * 78)
    rows = []
    for r in sweep:
        rows.append([
            f"{r['fraction']:.2f}", r["docs"], r["chunks_seen"],
            r["unique_chunks"], r["duplicate_chunks"],
            _fmt_num(r["dedup_ratio"], 3),
            _human_bytes(r["stored_total_bytes"]),
            _human_bytes(r["no_dedup_modelled_bytes"]),
            f"{r['storage_reduction'] * 100:.1f}%",
        ])
    print(_render_table(
        ["dup frac", "docs", "seen", "unique", "dupes", "dedup_ratio",
         "stored", "no-dedup model", "reduction"],
        rows,
    ))
    print()


def _print_reliability(rel):
    print("=" * 78)
    print("RELIABILITY  (persist -> reopen -> requery + compression integrity)")
    print("=" * 78)
    print(f"  restart_equivalent : {rel['restart_equivalent']}  "
          f"(top-3 doc ordering identical over {rel['queries_checked']} queries)")
    print(f"  integrity_ok       : {rel['integrity_ok']}  "
          f"(BLAKE3(normalise(text)) == chunk_id on {rel['checked']} chunks)")
    print()


def _print_final_decision(report):
    tc = report["targets_check"]
    print("=" * 78)
    print("FINAL DECISION  (plan section 22)")
    print("=" * 78)
    print(f"  Storage reduction (D vs A) : "
          f"{tc['storage_reduction_vs_A'] * 100:.1f}%  "
          f"(target >= {tc['storage_reduction_target'] * 100:.0f}%)  "
          f"-> {_pass_fail(tc['storage_pass'])}")
    print(f"  Quality  Recall@10 ratio   : "
          f"{tc['quality_recall10_ratio_vs_A']:.3f}  "
          f"(target >= {tc['quality_target']:.2f} of baseline)  "
          f"-> {_pass_fail(tc['quality_pass'])}")
    print(f"  Latency  D mean            : {tc['D_mean_latency_s'] * 1e3:.3f} ms "
          f"vs A {tc['A_mean_latency_s'] * 1e3:.3f} ms  "
          f"-> {'faster' if tc['D_faster_than_A'] else 'slower'}")
    print("-" * 78)
    print(f"  OVERALL: {_pass_fail(tc['overall_pass'])}"
          "  (storage >= 40% AND quality >= 90% of baseline)")
    print("=" * 78)
    print()


# ----------------------------------------------------------------- md report
def _write_markdown(path, dataset, report, sweep, rel):
    A = report["systems"]["A_float32"]
    D = report["systems"]["D_full"]
    tc = report["targets_check"]
    env = report["environment"]
    ing = report["ingest"]
    ds = report["dataset_stats"]

    def md_table(headers, rows):
        out = ["| " + " | ".join(str(h) for h in headers) + " |",
               "| " + " | ".join("---" for _ in headers) + " |"]
        for r in rows:
            out.append("| " + " | ".join(str(c) for c in r) + " |")
        return "\n".join(out)

    lines = []
    lines.append(f"# Hash Memory Engine — Evaluation Report: `{dataset}`\n")
    lines.append("## Environment\n")
    lines.append(f"- CPU: {env.get('cpu_model')} ({env.get('cpu_cores')} cores)")
    lines.append(f"- RAM: {_human_bytes(env.get('total_ram_bytes'))}")
    lines.append(f"- OS: {env.get('os')}")
    lines.append(f"- Python: {env.get('python')}, numpy {env.get('numpy')}, "
                 f"blake3 {env.get('blake3')}, zstandard {env.get('zstandard')}")
    eng = env.get("engine") or {}
    lines.append(f"- Embedder: {eng.get('embedder')} (dim={eng.get('embedding_dim')}, "
                 f"binary_bits={eng.get('binary_bits')})\n")

    lines.append("## Dataset\n")
    lines.append(f"- docs: {ds['num_docs']}, queries: {ds['num_queries']}, "
                 f"qrels: {ds['num_qrels']}")
    lines.append(f"- ingest: {ing['chunks_seen']} chunks seen, "
                 f"{ing['unique_chunks']} unique, "
                 f"{ing['duplicate_chunks']} duplicate chunks, "
                 f"{ing['cross_doc_collisions']} cross-doc collisions, "
                 f"{ing['seconds']:.3f}s\n")

    lines.append("## Results (Standard RAG A vs Full HME D)\n")
    rows = [
        ["Total storage", _human_bytes(A["storage"]["total_bytes"]),
         _human_bytes(D["storage"]["total_bytes"]),
         _pass_fail(tc["storage_pass"])],
    ]
    for metric in ("Recall@1", "Recall@5", "Recall@10", "MRR", "NDCG@10"):
        pf = _pass_fail(tc["quality_pass"]) if metric == "Recall@10" else "-"
        rows.append([metric, _fmt_num(A["metrics"][metric]),
                     _fmt_num(D["metrics"][metric]), pf])
    rows.append(["Avg latency (ms)", _fmt_num(A["latency"]["mean"] * 1e3, 3),
                 _fmt_num(D["latency"]["mean"] * 1e3, 3),
                 "faster" if tc["D_faster_than_A"] else "slower"])
    rows.append(["QPS", _fmt_num(A["latency"]["qps"], 1),
                 _fmt_num(D["latency"]["qps"], 1), "-"])
    lines.append(md_table(
        ["Metric", "Standard RAG (A)", "Hash Memory Engine (D)", "Pass/Fail"],
        rows))
    lines.append("")

    lines.append("## Per-system detail\n")
    ps_rows = []
    for key in ("A_float32", "B_int8", "C_binary", "D_full"):
        s = report["systems"][key]
        m = s["metrics"]
        ps_rows.append([
            key, s["mode"], _fmt_num(m["Recall@1"]), _fmt_num(m["Recall@10"]),
            _fmt_num(m["MRR"]), _fmt_num(m["NDCG@10"]),
            _human_bytes(s["storage"]["total_bytes"]),
            f"{s['storage_reduction_vs_A'] * 100:.1f}%",
        ])
    lines.append(md_table(
        ["System", "mode", "R@1", "R@10", "MRR", "NDCG@10", "Total", "vs A"],
        ps_rows))
    lines.append("")

    if sweep:
        lines.append("## Duplicate sweep\n")
        sw_rows = [[f"{r['fraction']:.2f}", r["chunks_seen"], r["unique_chunks"],
                    _fmt_num(r["dedup_ratio"], 3),
                    _human_bytes(r["stored_total_bytes"]),
                    f"{r['storage_reduction'] * 100:.1f}%"] for r in sweep]
        lines.append(md_table(
            ["dup frac", "seen", "unique", "dedup_ratio", "stored", "reduction"],
            sw_rows))
        lines.append("")

    if rel:
        lines.append("## Reliability\n")
        lines.append(f"- restart_equivalent: {rel['restart_equivalent']}")
        lines.append(f"- integrity_ok: {rel['integrity_ok']} "
                     f"({rel['checked']} chunks checked)\n")

    lines.append("## Final decision (plan section 22)\n")
    lines.append(f"- Storage reduction (D vs A): "
                 f"{tc['storage_reduction_vs_A'] * 100:.1f}% "
                 f"(target >= 40%) -> {_pass_fail(tc['storage_pass'])}")
    lines.append(f"- Quality Recall@10 ratio: "
                 f"{tc['quality_recall10_ratio_vs_A']:.3f} "
                 f"(target >= 0.90) -> {_pass_fail(tc['quality_pass'])}")
    lines.append(f"- **OVERALL: {_pass_fail(tc['overall_pass'])}**\n")

    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


# ----------------------------------------------------------------------- main
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate the Hash Memory Engine on a BEIR-format dataset.")
    parser.add_argument("--dataset", default="tiny",
                        help="tiny | a known BEIR name (%s) | a path to a "
                             "BEIR-format folder" % ", ".join(sorted(BEIR_URLS)))
    parser.add_argument("--download", action="store_true",
                        help="download the dataset if it is a known BEIR name "
                             "and not already present")
    parser.add_argument("--backend", default="hashing",
                        choices=["hashing", "auto", "sentence-transformers"],
                        help="embedding backend (default: hashing, fully offline)")
    parser.add_argument("--split", default="test",
                        help="qrels split to evaluate (default: test)")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--max-docs", type=int, default=None)
    parser.add_argument("--max-queries", type=int, default=None)
    parser.add_argument("--sweep", action="store_true",
                        help="also run the duplicate sweep + reliability check")
    parser.add_argument("--out", default=None,
                        help="path for the JSON report "
                             "(default: results/<dataset>.json)")
    args = parser.parse_args(argv)

    label, folder = _resolve_dataset(args.dataset, args.download)
    print(f"Loading dataset {label!r} from {folder} (split={args.split}) ...")
    try:
        corpus, queries, qrels = load_beir(folder, split=args.split)
    except FileNotFoundError:
        # scifact and friends ship a 'test' split; fall back gracefully.
        corpus, queries, qrels = load_beir(folder, split="test")

    corpus, queries, qrels = _truncate(
        corpus, queries, qrels, args.max_docs, args.max_queries)
    print(f"Loaded {len(corpus)} docs, {len(queries)} queries, "
          f"{len(qrels)} qrels.\n")

    config = Config(embedding_backend=args.backend)

    report = evaluate(config, corpus, queries, qrels, top_k=args.top_k)

    sweep = None
    rel = None
    if args.sweep:
        print("Running duplicate sweep ...")
        sweep = duplicate_sweep(config, corpus)
        print("Running reliability check ...")
        with tempfile.TemporaryDirectory() as tmp:
            rel = reliability_check(config, corpus, queries, tmp)

    # ---- print everything ----
    print()
    _print_environment(report["environment"])
    _print_results_table(report)
    _print_per_system(report)
    if sweep:
        _print_sweep(sweep)
    if rel:
        _print_reliability(rel)
    _print_final_decision(report)

    # ---- persist reports ----
    results_dir = os.path.join(_REPO_ROOT, "results")
    os.makedirs(results_dir, exist_ok=True)
    json_path = args.out or os.path.join(results_dir, f"{label}.json")
    payload = {"dataset": label, "report": report,
               "duplicate_sweep": sweep, "reliability": rel}
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    # Keep the markdown report next to the JSON one (same stem), so a custom
    # --out (e.g. a semantic run) never clobbers the default report.
    md_path = os.path.splitext(json_path)[0] + ".md"
    _write_markdown(md_path, label, report, sweep, rel)

    print(f"Wrote JSON report -> {json_path}")
    print(f"Wrote markdown report -> {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
