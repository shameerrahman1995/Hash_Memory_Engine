# Sprint 2 — Validate quality (spec)

Engine + eval harness are built and installed (`import hme`). Datasets are under
`datasets/`: tiny, scifact (5,183), nfcorpus (3,633), arguana (8,674),
fiqa (57,638), quora (522,931). BEIR loader: `from hme.eval.beir_loader import load_beir`.
Metrics: `from hme.eval.metrics import evaluate_run, recall_at_k`. Runner helpers:
`from hme.eval.runner import ingest_corpus, build_run`. Quantisers:
`from hme.quantization import make_rerank_store`. Engine now supports
`Config.rerank_backend` (float|float16|int8|pq), a `candidates` override on
`engine.search(...)`, and a no-answer guard via `Config.answer_min_score` +
`Config.refusal_message` (engine.answer refuses when best similarity < threshold
or nothing retrieved; refusal returns AnswerResult with empty `.sources`).

FIXED default config for all Sprint-2 runs (do NOT tune per dataset):
`Config(store_dir=":memory:", embedding_backend="sentence-transformers",
binary_bits=256, first_stage_candidates=100)`; INT8 rerank via a store built from
the ingested float vectors. Content addressing is on the document BODY (see
runner.ingest_corpus). All code: Python 3.9, numpy+stdlib (+optional ST), match repo style.

## Deliverable A — multi-dataset generalisation  (scripts/generalization.py)
The headline "minimum requirement": one fixed config across ≥3 datasets, HME
retains ≥90% of baseline Recall@10 on each. Per dataset:
1. build engine (fixed config, rerank_backend="float" so float vectors are kept),
2. `ingest_corpus(engine, corpus)` ONCE,
3. build an INT8 store from `engine.float_index.rows/.vectors` via make_rerank_store("int8", dim),
4. baseline = `build_run(engine, queries, "float", top_k=10)` -> evaluate_run,
5. HME-INT8 = set `engine.retriever.rerank_store = int8_store`,
   `engine.config.first_stage_candidates=100`, `build_run(engine, queries, "binary_rerank", 10)` -> evaluate_run,
6. total storage per system from engine.stats() component bytes (baseline float index vs int8 store).
Print a table: dataset | #docs | #chunks | baseline R@10 | HME-INT8 R@10 | retention% | PASS(>=90%) |
baseline MB | HME-INT8 MB | storage reduction%. Also NDCG@10 columns.
CLI: `--datasets scifact,nfcorpus,arguana,quora --backend sentence-transformers
--max-docs (per large dataset) --max-queries`. For quora use --max-docs 40000 --max-queries 800
(keep all qrels-referenced docs when truncating; print a WARNING when truncating).
Write results/generalization.json. RUN it on scifact,nfcorpus,arguana (full) + quora (subsampled)
and REPORT THE REAL NUMBERS honestly (semantic embedder). Runtime note: ST encoding is the cost;
the three small sets are the ≥3 minimum — if quora is too slow, still deliver the small three.

## Deliverable B — hard-semantic challenge set  (src/hme/eval/challenge.py + scripts/challenge_test.py + tests/test_challenge.py)
A PERMANENT challenge set probing small-but-critical distinctions binary codes may miss.
`challenge_set() -> list[dict]` items, each: {id, category, query, correct, distractor}
where `correct`/`distractor` are two near-identical short docs stating OPPOSITE/DIFFERENT facts,
and `query` should retrieve `correct`. Categories (>=2 items each): negation
("The treatment increased risk" vs "did not increase risk"), numbers ("limit is 15 GB" vs "50 GB"),
dates, versions ("Version 3.11 is supported" vs "3.12"), abbreviations, spelling errors,
short queries, opposite-facts. >=16 items total.
`run_challenge(embedder_backend, mode, binary_bits=256, rerank="int8") -> dict`: for each item ingest
the 2 docs into a fresh engine, query, and check whether `correct` outranks `distractor` (accuracy).
Report per-category and overall accuracy for modes: float, binary, binary_rerank(int8). scripts/challenge_test.py
runs it for BOTH backends (hashing + sentence-transformers) and prints a category x mode accuracy table;
writes results/challenge.json. tests/test_challenge.py (offline, hashing): challenge_set() has >=16 items
with required keys and >=2 per category; run_challenge('hashing','float') returns accuracy in [0,1] and
float mode overall accuracy >= binary mode overall accuracy (rerank recovers distinctions binary loses)
OR both == 1.0. Keep deterministic.

## Deliverable C — end-to-end answer + no-answer eval  (src/hme/eval/answer_eval.py + scripts/answer_eval.py + tests/test_answer_eval.py)
Uses the offline EchoLLM by default (extractive, grounded) with an optional real LLM hook.
`no_answer_questions() -> list[str]`: ~10 questions clearly outside a given corpus.
`evaluate_answers(engine, queries, qrels, corpus, min_score, sample=100) -> dict`:
- citation_correctness: fraction of answerable queries where the gold doc id (from qrels) is among the
  answer's cited sources (engine.answer returns .sources as doc ids since source==doc_id in ingest_corpus).
- groundedness: fraction of non-refused answers whose text is drawn from a retrieved chunk (substring/overlap check).
- answer_rate: fraction that produced an answer (not refused).
`evaluate_no_answer(engine, no_answer_qs, min_score) -> dict`: refusal_rate (should be HIGH) i.e. fraction
where engine.answer(...).sources == [] (refused). scripts/answer_eval.py: load scifact (subsample, e.g.
--max-queries 100), ingest with the fixed config + an INT8 rerank store, set a sensible answer_min_score
(default 0.25 for ST cosine; expose --min-score), report citation_correctness, groundedness, answer_rate on
answerable queries, and refusal_rate on no_answer_questions. Print a small table; write results/answer_eval.json.
Because the offline EchoLLM is extractive, factual-correctness/hallucination need a REAL LLM — document that
the same harness runs with `--llm openai` (hme.llm.OpenAICompatibleLLM) given an API key; do not fake those numbers.
tests/test_answer_eval.py (offline, hashing, small synthetic corpus): citation_correctness high on trivially
answerable queries; refusal_rate == 1.0 (or high) on out-of-corpus questions when min_score is set.

All three: run your verification, keep the FULL `pytest` suite green
(`cd /Users/shameer/protfolio/Hash_Memory_Engine && .venv/bin/python -m pytest -q`), do not edit files
outside your deliverable, and report REAL measured numbers (never fabricate).
