# Hash Memory Engine — Evaluation Report: `scifact`

## Environment

- CPU: Apple M1 Pro (8 cores)
- RAM: 16.0 GB
- OS: macOS-26.5.2-arm64-arm-64bit
- Python: 3.9.6, numpy 2.0.2, blake3 1.0.9, zstandard 0.25.0
- Embedder: sentence-transformers (dim=384, binary_bits=256)

## Dataset

- docs: 5183, queries: 300, qrels: 300
- ingest: 12084 chunks seen, 12084 unique, 0 duplicate chunks, 0 cross-doc collisions, 201.116s

## Results (Standard RAG A vs Full HME D)

| Metric | Standard RAG (A) | Hash Memory Engine (D) | Pass/Fail |
| --- | --- | --- | --- |
| Total storage | 30.1 MB | 27.1 MB | FAIL |
| Recall@1 | 0.4882 | 0.4915 | - |
| Recall@5 | 0.7484 | 0.7345 | - |
| Recall@10 | 0.8110 | 0.7827 | PASS |
| MRR | 0.6176 | 0.6125 | - |
| NDCG@10 | 0.6555 | 0.6462 | - |
| Avg latency (ms) | 23.793 | 18.523 | faster |
| QPS | 42.0 | 54.0 | - |

## Per-system detail

| System | mode | R@1 | R@10 | MRR | NDCG@10 | Total | vs A |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A_float32 | float | 0.4882 | 0.8110 | 0.6176 | 0.6555 | 30.1 MB | 0.0% |
| B_int8 | float | 0.4882 | 0.8110 | 0.6176 | 0.6555 | 13.5 MB | 55.2% |
| C_binary | binary | 0.3353 | 0.6397 | 0.4594 | 0.4929 | 9.4 MB | 68.7% |
| D_full | binary_rerank | 0.4915 | 0.7827 | 0.6125 | 0.6462 | 27.1 MB | 9.8% |

## Final decision (plan section 22)

- Storage reduction (D vs A): 9.8% (target >= 40%) -> FAIL
- Quality Recall@10 ratio: 0.965 (target >= 0.90) -> PASS
- **OVERALL: FAIL**
