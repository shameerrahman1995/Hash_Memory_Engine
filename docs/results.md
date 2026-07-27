# Results report

This document is the reporting template for a Hash Memory Engine (HME)
evaluation run, together with the classification and decision rules the numbers
are judged against. It follows the testing plan's Results Report Template
(§20), Result Classification (§19), Final Decision Rule (§22), and Final
Acceptance Criteria (§18).

Measured cells are left as placeholders. The real numbers are produced by
`scripts/evaluate.py`, which writes `results/<dataset>.json` (machine-readable)
and `results/<dataset>.md` (human-readable) for each run. Paste the generated
figures in, or read them directly from those files.

---

## Accuracy note (read this first)

The current offline default uses the **lexical `hashing` embedder**. As a
result, **absolute Recall / NDCG on semantic datasets like SciFact will be
modest** — the lexical embedder does not capture paraphrase-level meaning.

That is expected and is **not** the point of the evaluation. The headline wins
of the Hash Memory Engine are:

1. **Storage reduction** (dedup + compression + compact binary vectors), and
2. **Exact deduplication** (byte-identical content stored once).

Both are independent of the embedder's semantic strength. To measure strong
absolute retrieval quality, install the `embeddings` extra
(`pip install -e ".[embeddings]"`) and re-run with a sentence-transformers
backend. State this plainly whenever quoting Recall/NDCG numbers.

---

## Sprint 2 — Quality validation (multi-dataset, challenge set, answers)

Fixed config across every dataset (no per-dataset tuning): `all-MiniLM-L6-v2`,
256-bit codes, 100-candidate shortlist, INT8 rerank. Reproduce with
`scripts/generalization.py`, `scripts/challenge_test.py`, `scripts/answer_eval.py`.

**Multi-dataset generalisation — PASS on 4/4 datasets (minimum was ≥3 at ≥90%):**

| Dataset | #docs | Baseline R@10 | HME-INT8 R@10 | Retention | Storage reduction |
|---------|------:|--------------:|--------------:|----------:|------------------:|
| SciFact | 5,183 | 0.811 | 0.783 | **96.5%** | 52.4% |
| NFCorpus | 3,633 | 0.155 | 0.140 | **90.5%** | 52.4% |
| ArguAna | 8,674 | 0.704 | 0.698 | **99.2%** | 53.3% |
| Quora* | 40,941 | 0.969 | 0.969 | **100.0%** | 67.6% |

*Quora subsampled to 40k docs / 800 queries (522k full corpus). One fixed
config generalises: HME-INT8 keeps ≥90% of baseline Recall@10 everywhere while
cutting total storage 52–68%. NFCorpus is the tightest margin (it is a hard,
low-recall dataset — the absolute gap is tiny) but still clears the bar.

**Hard-semantic challenge set** (negation / numbers / dates / versions /
abbreviations / spelling / short queries / opposite facts, 18 items). Accuracy
distinguishing the correct fact from its opposite/near-duplicate distractor,
semantic embedder:

| Mode | Overall | Notable failures |
|------|--------:|------------------|
| Float | 1.00 | — |
| **Binary only** | **0.78** | versions ("3.11" vs "3.12") → 0.00; opposite facts ("rose" vs "fell") → 0.00 |
| **Binary + INT8 rerank** | **1.00** | none — recovers everything binary lost |

This is the concern made concrete: **pure binary codes erase small-but-critical
distinctions**, and the **INT8 rerank stage fully recovers them** — the exact
reason the two-stage design exists.

**End-to-end answers (offline EchoLLM, SciFact, INT8, min_score=0.25):**
citation_correctness 0.75, groundedness 1.00, answer_rate 1.00, no-answer
refusal_rate 0.60. Groundedness is 1.00 because EchoLLM is extractive; the
no-answer guard (`Config.answer_min_score`) refuses out-of-corpus questions but
at 0.25 lets 4/10 broad-topic trivia through — raise the floor for stricter
refusal. **Factual-correctness and hallucination-rate require a real LLM**
(`scripts/answer_eval.py --llm openai`); they are not measured offline and are
reported as N/A rather than fabricated.

---

## Sprint 1 — Quantised reranking (GO / NO-GO: PASSED)

The Sprint 1 blocker was full-system storage: the two-stage engine kept full
float32 rerank vectors, so it was only ~9% smaller than the baseline even though
retrieval quality and speed were already good. Sprint 1 replaces those vectors
with quantised rerank stores (FP16 / INT8 / PQ). Reproduce with:

```bash
python scripts/quantization_experiment.py --dataset scifact \
    --backend sentence-transformers --top-k 10 --candidates 100
```

**Decisive result — full SciFact, `all-MiniLM-L6-v2`, 12,084 chunks, 300 queries:**

| System | Recall@10 | NDCG@10 | Latency | Total storage | vs baseline | Milestone |
|--------|-----------|---------|---------|---------------|-------------|-----------|
| Float32 baseline | 0.811 | 0.656 | 25.7 ms | 29.2 MB | — | — |
| HME-FP32 (previous) | 0.783 | 0.646 | 17.1 ms | 27.1 MB | 7.0% smaller | no |
| HME-FP16 | 0.783 | 0.646 | 17.4 ms | 18.3 MB | 37.4% smaller | no (storage <40%) |
| **HME-INT8** | **0.783** | **0.645** | **14.9 ms** | **13.9 MB** | **52.4% smaller** | **PASS ✓** |
| HME-PQ (m=48) | 0.761 | 0.610 | 15.1 ms | 10.3 MB | 64.5% smaller | no (quality 93.8%) |

**HME-INT8 meets all four go/no-go targets simultaneously:** Recall@10 =
**96.5% of baseline**, NDCG@10 = **98.4% of baseline**, **42% faster** than the
baseline, and **52.4% smaller** total storage. This is the project's next major
milestone — the complete storage claim is now validated, not just speed/quality.

**Where the storage goes (measured breakdown):**

| Component | Baseline | Binary-only | HME-FP32 | HME-INT8 |
|-----------|---------:|------------:|---------:|---------:|
| Text blobs | 6.9 MB | 4.5 MB | 4.5 MB | 4.5 MB |
| Metadata DB | 4.5 MB | 4.5 MB | 4.5 MB | 4.5 MB |
| Float vectors | 17.7 MB | — | 17.7 MB | — |
| INT8 vectors | — | — | — | 4.5 MB |
| Binary codes | — | 0.4 MB | 0.4 MB | 0.4 MB |
| **Total** | **29.2 MB** | **9.4 MB** | **27.1 MB** | **13.9 MB** |

The float rerank vectors (17.7 MB) were the entire blocker; INT8 cuts them 4×.
The remaining large components are the text blobs and the SQLite metadata DB —
the next storage targets (metadata is currently ~4.5 MB of uncompressed row +
page overhead).

**Candidate-pool tuning (INT8 rerank):** the binary shortlist's *coverage@C*
(fraction of queries whose gold doc is anywhere in the C-pool — the ceiling
reranking can reach) and the final Recall@10:

| Candidates | Pool coverage@C | Final Recall@10 | NDCG@10 |
|-----------:|----------------:|----------------:|--------:|
| 20 | 0.713 | 0.699 | 0.593 |
| 50 | 0.783 | 0.738 | 0.618 |
| **100** | **0.864** | **0.783** | **0.645** |
| 200 | 0.912 | 0.788 | 0.646 |
| 500 | 0.948 | 0.808 | 0.654 |

**100 candidates is the recommended default** — near-peak quality at low
latency. Note that at C=500 the engine nearly recovers the full float baseline
(0.808 vs 0.811): the binary first stage is the recall ceiling, so a larger pool
buys back quality when top-end recall matters more than latency.

**PQ note:** product quantisation gives the smallest footprint (10.3 MB, 64.5%)
but drops to 93.8% of baseline Recall@10 — just under the 95% bar. It is the
right choice when storage dominates; INT8 is the balanced default. Its codebook
is a fixed overhead (~0.95 MB) that amortises only at scale.

Machine-readable: `results/quantization_scifact.json`.

---

## Measured results — SciFact (full BEIR test set)

Real, reproducible measurements on the complete SciFact dataset (5,183
documents → 12,084 chunks, 300 test queries). Reproduce with:

```bash
# semantic (real embedder — the fair quality test)
python scripts/evaluate.py --dataset scifact --backend sentence-transformers
# lexical (fully offline default)
python scripts/evaluate.py --dataset scifact --sweep
```

**With the real semantic embedder (`all-MiniLM-L6-v2`, 384-dim):**

| System | Mode | Recall@10 | NDCG@10 | Avg latency | Total storage | vs baseline |
|--------|------|-----------|---------|-------------|---------------|-------------|
| A — Float32 baseline | float | 0.811 | 0.656 | 37.1 ms | 30.1 MB | — |
| B — Int8 (index emulated) | float | 0.811 | 0.656 | 13.7 ms | 13.5 MB | 55.2% smaller |
| C — Binary only | binary | 0.640 | 0.493 | 15.4 ms | 9.4 MB | 68.7% smaller |
| **D — Full HME** | binary→float rerank | **0.783** | **0.646** | **21.8 ms** | 27.1 MB | 9.8% smaller |

Baseline Recall@10 = 0.811 / NDCG@10 = 0.656 matches the published
`all-MiniLM-L6-v2` BEIR SciFact figures, confirming the baseline is
implemented correctly.

**Headline findings (honest):**

- **Two-stage retrieval preserves quality *and* is faster.** Full HME retains
  **96.5% of baseline Recall@10** (0.783 vs 0.811) — above the ≥90% target —
  while running **41% faster** (21.8 ms vs 37.1 ms) at **70% higher QPS**. The
  binary shortlist shrinks the float reranking work.
- **Binary-only is the size/quality tradeoff:** 68.7% storage reduction but
  ~79% of baseline quality (Recall@10 0.640) — matching the plan's expectation
  that a pure binary stage loses recall, which is *why* the rerank stage exists.
- **Exact deduplication is embedder-independent** and scales with duplicate
  content: the D0→D80 sweep measures **0% → 78.9%** total storage reduction
  (lexical run; the dedup math is identical for any embedder).
- **Open tension the evaluation surfaces:** the *currently implemented* full
  engine (D) keeps float vectors for reranking, so its **standalone index is
  not smaller** (total 9.8% reduction). Meeting the plan's ≥40% storage target
  *at full quality* requires compressing the rerank vectors — int8 quantisation
  (projected 55.2% at 100% quality, system B) or product quantisation. This is
  Phase 4 on the roadmap and is marked **planned**, not done.

Full machine-readable numbers: `results/scifact_semantic.json` (semantic) and
`results/scifact.json` (lexical, with the duplicate sweep).

---

## Test summary (§20)

Fill this block per run. Values marked *auto* are captured by the harness'
environment block and written into `results/<dataset>.json`.

| Field | Value |
| --- | --- |
| Test date | TBD |
| Software version | TBD |
| Git commit | TBD |
| Dataset | TBD (e.g. tiny / scifact) |
| Number of documents | see `results/<dataset>.json` |
| Number of chunks | see `results/<dataset>.json` |
| Duplicate percentage | TBD (0.0 unless `add_duplicates` used) |
| Hardware | *auto* (CPU, cores, RAM — see environment block) |
| Embedding model | hashing (offline default) unless overridden |
| LLM | EchoLLM (offline extractive) unless overridden |

---

## Results table (§20)

Standard RAG = System A (float32 baseline). Hash Memory Engine = System D (full,
`binary_rerank`). Populate from `results/<dataset>.json`; Pass/Fail is judged
against the thresholds in [Final decision rule](#final-decision-rule-22).

| Metric | Standard RAG (A) | Hash Memory Engine (D) | Difference | Pass/Fail |
| --- | --- | --- | --- | --- |
| Total storage | see `results/<dataset>.json` | see `results/<dataset>.json` | TBD | TBD |
| RAM usage | see `results/<dataset>.json` | see `results/<dataset>.json` | TBD | TBD |
| Recall@1 | see `results/<dataset>.json` | see `results/<dataset>.json` | TBD | TBD |
| Recall@5 | see `results/<dataset>.json` | see `results/<dataset>.json` | TBD | TBD |
| Recall@10 | see `results/<dataset>.json` | see `results/<dataset>.json` | TBD | TBD |
| Average retrieval latency | see `results/<dataset>.json` | see `results/<dataset>.json` | TBD | TBD |
| p95 retrieval latency | see `results/<dataset>.json` | see `results/<dataset>.json` | TBD | TBD |
| Queries per second | see `results/<dataset>.json` | see `results/<dataset>.json` | TBD | TBD |
| Ingestion time | see `results/<dataset>.json` | see `results/<dataset>.json` | TBD | TBD |
| Answer accuracy | see `results/<dataset>.json` | see `results/<dataset>.json` | TBD | TBD |
| Hallucination rate | see `results/<dataset>.json` | see `results/<dataset>.json` | TBD | TBD |
| Duplicate elimination | see `results/<dataset>.json` | see `results/<dataset>.json` | TBD | TBD |

> Reminder: with the lexical embedder the Recall/NDCG cells will be modest on
> semantic datasets; the storage and duplicate-elimination cells are the ones
> that carry the headline claim.

---

## Result classification (§19)

Classify each run into one of three buckets:

- **Failed result**
  - Storage reduction < 40 % vs. the float32 baseline, **or**
  - Retrieval quality < 90 % of baseline (Recall@k / MRR / NDCG), **or**
  - Data corruption / integrity failure, **or**
  - Latency more than 10 % worse than baseline with no offsetting storage win.
- **Promising result**
  - Storage reduction ≥ 40 % **and**
  - Retrieval quality ≥ 90 % of baseline **and**
  - No corruption, **and**
  - Latency within ~10 % of baseline.
- **Strong result**
  - Storage reduction ≥ 60 % **and**
  - Retrieval quality ≥ 95 % of baseline **and**
  - Retrieval no slower than baseline (equal or faster) **and**
  - Stable and correct at scale with no integrity failures.

---

## Final decision rule (§22)

### Continue to the next stage if ALL hold

- Storage reduction **≥ 40 %** versus the float32 baseline.
- Retrieval quality **≥ 90 %** of baseline (Recall@k / MRR / NDCG).
- **No data corruption** — every stored chunk verifies against its BLAKE3
  content address; restart reproduces identical top results.
- **Stable at 100k** chunks (correct results, workable latency).
- **Grounded answers** — the end-to-end answer path cites retrieved source text
  and declines when nothing relevant is retrieved (no fabrication).
- Retrieval latency **≤ 10 % worse** than baseline.

### Commercially viable if ALL hold

- Storage reduction **≥ 60 %** versus the float32 baseline.
- Retrieval quality **≥ 95 %** of baseline.
- Retrieval is **faster** than baseline.
- **Stable at 1M** chunks.
- **Easy integration** (drop-in Python API / CLI / framework adapters).

---

## Final acceptance criteria (§18)

| # | Criterion | Target | How measured | Status |
| --- | --- | --- | --- | --- |
| 1 | Storage reduction | ≥ 50 % vs. float32 baseline (System A) | `storage_model` totals, System D vs. A | TBD — see `results/<dataset>.json` |
| 2 | Retrieval quality retention | ≥ 90–95 % of baseline Recall@k / MRR / NDCG | `hme.eval.metrics`, System D vs. A | TBD |
| 3 | Reproducibility | Deterministic, offline regeneration | Fixed seeds + `hashing` embedder; re-run matches | TBD |
| 4 | Scalability (MVP) | Correct + workable through ~1M chunks | `--max-docs` sweeps (numpy brute-force; 1M = future work) | TBD |
| 5 | Integrity / reliability | No corruption; restart-equivalent | `runner.reliability_check` (BLAKE3 recompute + reopen) | TBD |
| 6 | Grounded answers | Cited answers; declines when nothing relevant | `engine.answer` + missing-answer check | TBD |
| 7 | Latency | ≤ 10 % worse than baseline (goal: faster) | p50/p95/p99 + qps per system | TBD |

---

## How results are generated

Run the harness (see [`docs/testing.md`](testing.md) for full flags):

```bash
python scripts/evaluate.py --dataset tiny
python scripts/evaluate.py --dataset scifact --download --sweep
```

`scripts/evaluate.py`:

1. Loads the dataset (BEIR format), optionally downloading it.
2. Ingests once into a single engine (dedup + compression on).
3. Runs each system (A–D) in its retrieval mode.
4. Computes metrics, latency percentiles + qps, and the storage model.
5. With `--sweep`, adds the duplicate sweep (D0–D80) and the reliability check.
6. Writes `results/<dataset>.json` and `results/<dataset>.md`, and prints the
   environment block, the Results Table above, the storage reduction vs.
   baseline, and a Final Decision block (PASS/FAIL against §22).

Copy the generated numbers into the tables above, or link straight to the files
in `results/`.
