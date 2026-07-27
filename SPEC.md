# Hash Memory Engine — Implementation Spec (MVP)

This is the contract every module must satisfy. Read `src/hme/config.py` and
`src/hme/types.py` first — those are the SHARED, ALREADY-WRITTEN contracts.
Do not modify config.py or types.py. Import from them.

Package import style: modules live in `src/hme/`. Within the package import as
`from .config import Config` and `from .types import Chunk, ChunkRecord, ...`.

Python 3.9 compatible. Allowed deps: numpy, blake3, zstandard (installed).
sentence-transformers / faiss are OPTIONAL — import lazily inside try/except so
the engine works fully offline without them.

---

## src/hme/normalise.py
```
NORMALISATION_VERSION  # re-export from config
def normalise(text: str, version: str = NORMALISATION_VERSION) -> str
```
Deterministic rules (Phase 2): convert CRLF/CR -> LF; strip trailing whitespace
on each line; strip leading/trailing blank lines; ensure UTF-8 (str already is);
NO lowercasing; preserve punctuation; collapse runs of >1 blank line to a single
blank line. Must be idempotent: `normalise(normalise(x)) == normalise(x)`.

## src/hme/chunking.py
```
def chunk_text(text: str, chunk_size: int, overlap: int) -> list[Chunk]
```
Word-based sliding window. Split on whitespace into words; windows of
`chunk_size` words stepping by `chunk_size - overlap`. `Chunk.text` is the
normalised joined words (call normalise on each chunk). `position` is 0-based
window index; `start`/`end` are word offsets. Handle empty/short text (one chunk).
overlap must be < chunk_size (raise ValueError otherwise).

## src/hme/hashing.py
```
def hash_content(text: str, algorithm: str = "blake3") -> str   # hex digest
def chunk_id_for(normalised_text: str, algorithm: str = "blake3") -> str
```
blake3 via `blake3` package; sha256 via hashlib. UTF-8 encode. Deterministic.

## src/hme/compression.py
```
class Compressor:
    def __init__(self, level: int = 10)
    def compress(self, data: bytes) -> bytes
    def decompress(self, data: bytes) -> bytes
    algorithm: str = "zstd"
```
Use `zstandard`. Round-trip must be exact. Also module-level helpers
`compress(data, level)` / `decompress(data)`.

## src/hme/metadata.py  (SQLite; also stores compressed blobs)
```
class MetadataStore:
    def __init__(self, db_path: str)          # creates schema if absent
    def has_chunk(self, chunk_id: str) -> bool
    def add_document(self, document_id, source, title) -> None
    def add_chunk(self, record: ChunkRecord, blob: bytes) -> None
    def get_chunk(self, chunk_id: str) -> Optional[ChunkRecord]
    def get_blob(self, chunk_id: str) -> Optional[bytes]
    def get_chunks_by_rows(self, rows: list[int]) -> list[ChunkRecord]  # ordered
    def get_text(self, chunk_id, compressor) -> str   # get_blob + decompress
    def count_chunks(self) -> int
    def next_vector_row(self) -> int          # == count of chunks currently stored
    def iter_chunks(self)                      # yields ChunkRecord in row order
    def storage_stats(self) -> dict            # raw_text_bytes, compressed_text_bytes, metadata_bytes, chunk_count
    def close(self)
```
Tables: `documents`, `chunks` (columns == ChunkRecord fields), `blobs(chunk_id, data BLOB)`.
`vector_row` is the row index into the vector matrices; assign sequentially as chunks
are added. `get_chunks_by_rows` returns records whose vector_row is in the given list,
in the SAME order as the input list.

## src/hme/embeddings.py
```
class Embedder:                       # abstract-ish base
    dim: int
    def embed(self, texts: list[str]) -> np.ndarray   # (n, dim) float32, L2-normalised
    def embed_one(self, text: str) -> np.ndarray       # (dim,) float32
    name: str

class HashingEmbedder(Embedder):      # deterministic, offline fallback
    def __init__(self, dim: int = 384)
class SentenceTransformerEmbedder(Embedder):  # optional, lazy import
    def __init__(self, model_name: str)

def get_embedder(config: Config) -> Embedder
```
HashingEmbedder: deterministic feature-hashing of word unigrams+bigrams into
`dim` buckets (signed hashing), then L2-normalise. Must be stable across runs
(use hashlib/blake3 of tokens, NOT Python's salted hash()). get_embedder honours
config.embedding_backend: "hashing" -> HashingEmbedder; "sentence-transformers" ->
ST (raise if unavailable); "auto" -> try ST, fall back to HashingEmbedder.
When ST loads, set config-independent real dim from the model.

## src/hme/binary_codes.py
```
def binarize(vectors: np.ndarray, bits: int, method: str = "sign", seed: int = 0) -> np.ndarray
    # returns uint8 packed codes, shape (n, bits//8)
def binarize_one(vector, bits, method="sign", seed=0) -> np.ndarray   # (bits//8,)
def hamming_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray
    # a: (n, nbytes) uint8, b: (nbytes,) uint8 -> (n,) int distances via XOR+popcount
```
"sign": if bits == vector dim, threshold at 0 (>=0 -> 1). If bits != dim, use a
fixed random projection (seeded) to `bits` dims then sign. "random-projection":
seeded Gaussian projection to `bits` then sign. Pack with np.packbits. Popcount
via a 256-entry uint8 lookup table (fast, no external deps).

## src/hme/indexing.py
```
class FloatIndex:
    def __init__(self, dim: int)
    def add(self, rows: np.ndarray, vectors: np.ndarray) -> None   # rows: int ids
    def search(self, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]  # (rows, scores) cosine desc
    def save(self, path: str); @classmethod load(cls, path) -> FloatIndex
    size: int
class BinaryIndex:
    def __init__(self, nbytes: int)
    def add(self, rows: np.ndarray, codes: np.ndarray) -> None
    def search(self, query_code: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]  # (rows, distances) hamming asc
    def save(self, path: str); @classmethod load(cls, path) -> BinaryIndex
    size: int
```
Pure-numpy brute force (fine to 1M for MVP). Vectors assumed L2-normalised so
cosine == dot product. `rows` are the vector_row ids stored in metadata; search
returns those ids, not positional offsets. Optionally use faiss if importable, but
numpy fallback is REQUIRED and is the default. save/load via np.savez.

## src/hme/reranking.py
```
class FloatReranker:
    def __init__(self, float_index: FloatIndex)
    def rerank(self, query_vec, candidate_rows: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]
```
Fetch the float vectors for candidate_rows from the FloatIndex, cosine vs query,
return top-k (rows, scores) sorted desc. FloatIndex must expose
`vectors_for_rows(rows) -> np.ndarray`.

## src/hme/retrieval.py
```
class Retriever:
    def __init__(self, config, metadata, embedder, float_index, binary_index, compressor)
    def search(self, query: str, top_k: int = None, mode: str = None) -> list[RetrievalResult]
```
Modes:
- "float": float_index.search(qvec, top_k)
- "binary": binary_index.search(qcode, top_k)
- "binary_rerank": binary_index.search(qcode, first_stage_candidates) -> FloatReranker -> top_k
Map returned rows -> ChunkRecords (metadata.get_chunks_by_rows), decompress text,
build RetrievalResult with score. For "binary" mode score = -hamming (so higher better).

## src/hme/llm.py
```
class EchoLLM:      # offline default; returns a grounded extractive answer
    def generate(self, system: str, context: str, question: str) -> str
class OpenAICompatibleLLM:  # lazy import openai; base_url + model configurable
    def __init__(self, model, base_url=None, api_key=None)
    def generate(self, system, context, question) -> str
```
EchoLLM must NOT need network: produce a short answer that quotes the most
relevant retrieved sentences and lists sources. LLM only ever receives original
text, never hashes (plan requirement).

## src/hme/pipeline.py  (the public SDK — this is the headline API)
```
class HashMemoryEngine:
    def __init__(self, config: Config = None)
    def ingest(self, path: str) -> IngestStats            # file or directory (.txt/.md)
    def ingest_text(self, text, source, title=None, document_id=None) -> None
    def finalize(self) -> None                            # flush indexes to memory/disk-ready
    def search(self, query, top_k=None, mode=None) -> list[RetrievalResult]
    def answer(self, query, top_k=None, mode=None, llm=None) -> AnswerResult
    def stats(self) -> dict                               # storage + counts
    def save(self); def load(self)                        # persist/restore whole engine
    @classmethod def open(cls, store_dir) -> HashMemoryEngine
```
Ingest pipeline per Phase 1-6: read -> normalise -> chunk -> hash -> dedup (skip if
has_chunk) -> compress -> embed -> binary code -> add to both indexes + metadata.
Batch embeds unique chunks. `answer` builds prompt (system + retrieved chunks +
question + citation requirement) and calls the llm (default EchoLLM). Returns
AnswerResult with timings. Matches the Example Python API from the plan:
`engine.ingest("./documents")`, `engine.search(query=..., top_k=5)`, `engine.answer(...)`.

## src/hme/__init__.py
Export: HashMemoryEngine, Config, default_config, and the public types.
```
__version__ = "0.1.0"
```

---

## Tests (pytest) in tests/
- test_normalise.py: idempotency, CRLF handling, no lowercasing.
- test_hashing.py: determinism, blake3 vs sha256 differ, same text -> same id.
- test_chunking.py: overlap correctness, positions, short text.
- test_deduplication.py: ingesting duplicate content stores each unique chunk once;
  dedup_ratio > 0 on duplicate-heavy input; unique count correct.
- test_compression.py: round-trip exact; compressed_size recorded; ratio > 1 on repetitive text.
- test_indexing.py: FloatIndex returns nearest by cosine; BinaryIndex hamming correct;
  save/load round-trip.
- test_retrieval.py: end-to-end ingest small corpus, query returns the right source in
  top_k for all three modes; two-stage recall >= binary-only on a crafted set.
All tests must run OFFLINE (use HashingEmbedder via Config(embedding_backend="hashing")).

## scripts/
- ingest.py: CLI `python -m scripts.ingest --store DIR --path FILE_OR_DIR`
- query.py:  CLI `--store DIR --query "..." --top-k 5 --mode binary_rerank`
- build_index.py: rebuild/save indexes for a store.
- benchmark.py: generate a synthetic corpus with a controllable duplicate ratio,
  run configs A-F (float32/float16/int8/binary/binary+rerank/full), print a table of
  storage bytes, Recall@1/5/10, MRR, ingest & query latency (p50/p95/p99). Uses
  HashingEmbedder so it runs offline. Also a `--duplicates 0.0..0.8` sweep.

## adapters/  (Phase 8, keep minimal but real)
- openai_compatible.py: thin wrapper exposing engine.answer via an OpenAI-compatible LLM.
- langchain_adapter.py / llamaindex_adapter.py: Retriever shims guarded by lazy import
  (no hard dep); clearly documented as optional.
