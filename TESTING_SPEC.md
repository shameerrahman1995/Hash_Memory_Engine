# Hash Memory Engine — Evaluation Harness Spec

Builds the Testing & Results Plan on top of the existing engine. The engine is
implemented and installed editable (`import hme`). Read these first:
- `README.md`, `SPEC.md` (engine contract)
- `src/hme/pipeline.py` (HashMemoryEngine: ingest_text, search, answer, stats, save, open, close)
- `src/hme/types.py` (RetrievalResult has: chunk_id, text, source, title, position, score, document_id)
- `src/hme/config.py`

New code lives in the subpackage `src/hme/eval/`. Python 3.9, `from __future__ import annotations`,
numpy + stdlib only (NO `beir`, NO torch — we implement the BEIR *format* ourselves so eval is
offline and light). All eval must run offline with `Config(embedding_backend="hashing")`.

BEIR data model (the format, not the pip package):
- corpus: `dict[str, dict]` -> `{doc_id: {"title": str, "text": str}}`
- queries: `dict[str, str]` -> `{query_id: text}`
- qrels: `dict[str, dict[str, int]]` -> `{query_id: {doc_id: relevance_int}}`
- run (a system's output): `dict[str, dict[str, float]]` -> `{query_id: {doc_id: score}}` (higher=better)

---

## src/hme/eval/beir_loader.py
```
def load_beir(data_folder: str, split: str = "test") -> tuple[dict, dict, dict]
    # reads {folder}/corpus.jsonl, {folder}/queries.jsonl, {folder}/qrels/{split}.tsv
    # corpus.jsonl lines: {"_id","title","text",...}; queries.jsonl: {"_id","text",...}
    # qrels tsv: header row 'query-id\tcorpus-id\tscore' then rows. score>0 == relevant.
    # queries dict is filtered to only those present in the qrels split (BEIR convention).
    # returns (corpus, queries, qrels)
def download_beir(name: str, out_dir: str = "datasets") -> str
    # name in a known map (scifact, nfcorpus, fiqa, quora, arguana, trec-covid) OR a full URL.
    # downloads the zip from the UKP mirror, unzips to out_dir/<name>/, returns that folder.
    # If already present (corpus.jsonl exists), skip re-download. Use urllib + zipfile (stdlib).
BEIR_URLS: dict[str,str]   # name -> zip url (UKP mirror)
```

## src/hme/eval/metrics.py  (pure functions; run/qrels in the BEIR model above)
```
def recall_at_k(qrels, run, k) -> float
def precision_at_k(qrels, run, k) -> float
def mrr(qrels, run, k=None) -> float          # reciprocal rank of first relevant, averaged
def ndcg_at_k(qrels, run, k) -> float          # standard nDCG with graded rels
def evaluate_run(qrels, run, k_values=(1,5,10)) -> dict
    # returns {"Recall@1":..,"Recall@5":..,"Recall@10":..,"P@1":..,"MRR":..,"NDCG@10":..}
```
Ranking per query = docs sorted by score desc (stable). A query with no relevant doc in qrels is
skipped in averages. Match standard IR definitions; recall@k = (#relevant retrieved in top k)/(#relevant).

## src/hme/eval/datasets.py
```
def load_jsonl(path) -> list[dict]
def add_duplicates(corpus: dict, duplicate_percentage: float, seed: int = 42) -> dict
    # EXACTLY the plan's algorithm: adds new doc ids "duplicate-{n}-{srcid}" with deepcopy content
    # so that ~duplicate_percentage of the RESULT is duplicated content. 0<=pct<1 else ValueError.
def make_near_duplicates(text: str) -> list[str]   # a few paraphrase variants of a sentence
def semantic_pairs() -> dict
    # returns the plan's labelled similar/different sentence groups for Phase 2 similarity tests:
    # {"similar": [[...],[...]], "different": [[...]]}
def write_tiny_dataset(folder: str) -> str   # writes the plan's 4-doc corpus + 3 queries + qrels
```

## src/hme/eval/environment.py
```
def capture_environment(engine=None) -> dict
    # CPU model (platform.processor / sysctl on darwin), cpu cores (os.cpu_count),
    # total RAM (best-effort: os.sysconf or sysctl; None if unknown), OS (platform.platform),
    # python version, numpy/blake3/zstandard versions, and if engine given: embedder name, dim,
    # binary_bits, chunk_size, top_k. Never raise — unknown fields -> None/"unknown".
def rss_bytes() -> int   # current process RSS via resource.getrusage (bytes; mac reports bytes*? normalise)
```

## src/hme/eval/runner.py  (the core evaluator)
```
def ingest_corpus(engine, corpus: dict) -> IngestStats-like dict
    # ingest_text per doc with document_id=doc_id, source=doc_id, title=doc.get("title","").
    # concatenate title + "\n" + text. Returns dict incl. docs, chunks_seen, unique_chunks,
    # duplicate_chunks, cross_doc_collisions (docs whose content fully deduped into another doc).

def build_run(engine, queries: dict, mode: str, top_k: int, candidates: int = None) -> dict
    # for each query: engine.search(q, top_k=candidates or max(top_k*5,50), mode=mode),
    # aggregate chunk results -> per document_id keep MAX score -> return {qid: {docid: score}}.
    # Also collect per-query latency (seconds) as build_run.last_latencies (list) OR return via
    # a variant; expose latency stats. Prefer: return (run, latencies_list).

SYSTEMS = [  # maps the plan's System A-D to engine modes + a storage model
  {"key":"A_float32","label":"Float32 baseline","mode":"float","index_dtype":"float32","dedup":False,"compress":False},
  {"key":"B_int8","label":"Int8 quantised","mode":"float","index_dtype":"int8","dedup":True,"compress":True},
  {"key":"C_binary","label":"Binary only","mode":"binary","index_dtype":"binary","dedup":True,"compress":True},
  {"key":"D_full","label":"Full HME","mode":"binary_rerank","index_dtype":"binary+float","dedup":True,"compress":True},
]

def storage_model(engine, system) -> dict
    # compute component bytes per the plan's storage table:
    #   text_bytes: baseline(no dedup,no compress)=sum(original over ALL ingested incl dup docs);
    #               dedup+compress = engine compressed_text_bytes (deduped).
    #   index_bytes: float32 = n*dim*4; int8 = n*dim*1; binary = n*(bits/8); binary+float = both.
    #   metadata_bytes from engine.stats().
    # n = unique chunk count. "no dedup" text/index multiply by (total_chunks_seen/unique) factor
    # to model a standard RAG that stores duplicates too. Return {text,index,metadata,total} bytes.
    # DOCUMENT every emulation clearly.

def evaluate(config, corpus, queries, qrels, systems=SYSTEMS, k_values=(1,5,10), top_k=10) -> dict
    # ingest once into ONE engine (dedup+compress on); for each system run build_run in its mode,
    # compute metrics + latency percentiles (p50/p95/p99, qps) + storage_model. Baseline = A.
    # Return a structured report: {environment, dataset_stats, ingest, systems:{key:{metrics,latency,storage,
    # storage_reduction_vs_A, quality_vs_A}}, targets_check}. Also compute storage reduction of the FULL
    # engine (compressed+dedup+binary) vs the Float32 baseline standard-RAG size.

def duplicate_sweep(config, corpus, fractions=(0.0,0.1,0.3,0.5,0.8)) -> list[dict]
    # for each fraction: add_duplicates(corpus, f); ingest into a fresh engine; record
    # total docs, chunks_seen, unique_chunks, dedup_ratio, stored bytes, and storage reduction vs
    # the no-dedup size. Demonstrates exact-dedup benefit (plan Phase 4 / D0-D80).

def reliability_check(config, corpus, queries, tmp_dir) -> dict
    # save an engine to disk, reopen via HashMemoryEngine.open, re-run a few queries, assert the
    # top results are identical (restart test). Also compression integrity: for a sample of chunks,
    # decompress via metadata.get_text and recompute BLAKE3(normalised) == stored chunk_id.
    # Return {restart_equivalent: bool, integrity_ok: bool, checked: int}.
```
Notes: keep the chunk->doc aggregation honest. Because content-addressed dedup collapses documents
with *identical* text, count and REPORT `cross_doc_collisions`; standard BEIR corpora have ~0 so it
does not distort retrieval, but the eval must surface it.

## scripts/evaluate.py  (CLI orchestrator)
```
python scripts/evaluate.py --dataset tiny            # uses datasets/tiny
python scripts/evaluate.py --dataset scifact --download   # download if missing, then eval
python scripts/evaluate.py --dataset PATH            # any BEIR-format folder
  optional: --backend hashing --top-k 10 --max-docs N --max-queries N --sweep --out results/NAME.json
```
Loads dataset (download_beir if --download and missing), runs evaluate() + (if --sweep)
duplicate_sweep() + reliability_check(), prints:
  - environment block (plan §3),
  - the plan's Results Table (§20): Metric | Standard RAG (A) | Hash Memory Engine (D) | Difference | Pass/Fail,
  - per-system Recall@1/5/10, MRR, NDCG@10, latency p50/p95/p99, qps, storage components,
  - storage reduction vs baseline + duplicate sweep table,
  - a Final Decision block vs plan §22 (storage>=40% & quality>=90% of baseline etc.) with PASS/FAIL,
  - writes a JSON report to results/ and a markdown report to results/<dataset>.md.
Use --max-docs/--max-queries to keep large datasets fast; print when truncation happens.

## scripts/download_datasets.py
Thin CLI over download_beir: `python scripts/download_datasets.py scifact nfcorpus ...`.

## Tests (pytest, offline) in tests/
- tests/test_metrics.py: hand-built qrels/run with known answers -> exact Recall@k/MRR/NDCG values.
- tests/test_beir_loader.py: load datasets/tiny; assert 4 docs, 3 queries, 3 qrels; download map has scifact.
- tests/test_eval_datasets.py: add_duplicates at 0.0/0.5 produces expected counts and identical content;
  ValueError out of range; write_tiny_dataset round-trips via load_beir.
- tests/test_eval_runner.py: end-to-end on datasets/tiny -> the correct doc is top-1 for each query in
  float & binary_rerank; dedup collapses doc-4 into doc-1 (unique chunks==3, one cross-doc collision);
  duplicate_sweep shows storage reduction increasing with fraction; storage_model(D) total < model(A) total.
- tests/test_reliability.py: save->open->requery equivalence (tmp_path); BLAKE3 recompute integrity on
  a small ingested corpus (decompress -> chunk_id_for(normalise(text)) == stored id).
- tests/test_regression_golden.py: permanent golden thresholds on datasets/tiny (e.g. Recall@1==1.0 for
  float mode, dedup exact==1 duplicate). This is the plan's Phase 12 golden test.

## docs/
- docs/testing.md: how to run the harness, the 12 test phases mapped to what exists, dataset order
  (tiny -> SciFact -> Quora -> TREC-COVID -> MS MARCO), how to add datasets, honest limitations
  (hashing embedder is lexical; install sentence-transformers for semantic quality; dedup collapses
  identical documents).
- docs/results.md: the plan's Results Report Template (§20) + a slot to paste measured SciFact/tiny
  numbers + the Result Classification (§19) and Final Decision (§22) framing.
