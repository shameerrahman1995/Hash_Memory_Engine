# Quantised Reranking — interface spec (Sprint 1)

Goal: keep the two-stage quality benefit WITHOUT storing full float32 rerank
vectors. Implement real quantisers that replace the float32 rerank store.

New module: `src/hme/quantization.py`. Python 3.9, `from __future__ import annotations`,
numpy + stdlib ONLY (no sklearn/torch — implement a tiny numpy k-means for PQ).

All rerank stores share this interface. Vectors are L2-normalised float32 embeddings,
so dot product == cosine. `rows` are the engine's `vector_row` ids; `score()` receives a
subset of those ids (the binary shortlist) and must return one score per candidate,
higher = better, aligned to `candidate_rows` order.

```python
class RerankStore:
    kind: str            # "float32" | "float16" | "int8" | "pq"
    dim: int
    size: int            # number of stored vectors

    def build(self, rows: np.ndarray, vectors: np.ndarray) -> None
        # ingest all float32 vectors (n, dim) with their row ids (n,). Trains/quantises.
    def score(self, query: np.ndarray, candidate_rows: np.ndarray) -> np.ndarray
        # (len(candidate_rows),) float scores (approx dot(query, vector)), higher=better.
        # Unknown rows -> -inf.
    def nbytes(self) -> int
        # TOTAL bytes this store would occupy on disk/in RAM for the vector data it holds,
        # INCLUDING any codebooks/scales. This is the number reported in storage tables.
    def per_vector_bytes(self) -> float
        # nbytes excluding fixed overhead (codebook), divided by size — for scaling estimates.
    def save(self, path: str) -> None          # np.savez
    @classmethod
    def load(cls, path: str) -> "RerankStore"
```

Concrete stores (all subclasses):

- `FloatRerankStore(dim)` — reference. Stores float32 (n,dim). nbytes = n*dim*4.
  score = exact dot. This wraps today's behaviour behind the uniform API.

- `FP16RerankStore(dim)` — store vectors as float16. score dequantises to float32 then dot.
  nbytes = n*dim*2. Near-lossless for normalised embeddings.

- `Int8RerankStore(dim)` — per-vector SYMMETRIC int8 quantisation:
  scale_i = max(abs(v_i)) / 127 (guard 0); code = round(v/scale) clipped to [-127,127] as int8.
  Reconstruct v ~= code * scale. Store int8 codes (n,dim) + float32 scales (n,).
  score(query) = (codes.astype(f32) @ query) * scale  (per candidate). nbytes = n*dim + n*4.

- `PQRerankStore(dim, m=48, k=256, iters=12, seed=0)` — product quantisation:
  split dim into m subspaces (dim must be divisible by m; if not, pad/raise clearly).
  Train k centroids per subspace with a small numpy k-means (k-means++ or random init,
  `iters` Lloyd iterations, deterministic via seed). Store per-vector codes (n, m) uint8
  and codebooks (m, k, dim/m) float32. score via ADC: for the query, precompute a
  (m, k) table of dot(query_subvec_j, centroid) then sum table[j, code[:,j]] per candidate.
  nbytes = n*m + m*k*(dim/m)*4  (codes + codebook).

Factory:
```python
def make_rerank_store(kind: str, dim: int, **kwargs) -> RerankStore
    # "float32"->Float, "float16"->FP16, "int8"->Int8, "pq"->PQ (kwargs: m,k,iters,seed)
```

Correctness bar (unit tests, offline, deterministic):
- On random normalised vectors, ranking agreement (Spearman/top-k overlap) vs FloatRerankStore:
  FP16 ~ identical top-10; INT8 top-10 overlap >= 0.9 on average; PQ top-10 overlap >= 0.6.
- Reconstruction MSE ordering: fp16 < int8 < pq.
- nbytes ordering: pq < int8 < fp16 < float32 (for typical m).
- save/load round-trip preserves scores exactly.
