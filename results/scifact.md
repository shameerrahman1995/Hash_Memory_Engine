# Hash Memory Engine — Evaluation Report: `scifact`

## Environment

- CPU: Apple M1 Pro (8 cores)
- RAM: 16.0 GB
- OS: macOS-26.5.2-arm64-arm-64bit
- Python: 3.9.6, numpy 2.0.2, blake3 1.0.9, zstandard 0.25.0
- Embedder: hashing (dim=384, binary_bits=256)

## Dataset

- docs: 5183, queries: 300, qrels: 300
- ingest: 12084 chunks seen, 12084 unique, 0 duplicate chunks, 0 cross-doc collisions, 16.192s

## Results (Standard RAG A vs Full HME D)

| Metric | Standard RAG (A) | Hash Memory Engine (D) | Pass/Fail |
| --- | --- | --- | --- |
| Total storage | 30.1 MB | 27.1 MB | FAIL |
| Recall@1 | 0.1383 | 0.0900 | - |
| Recall@5 | 0.2417 | 0.1342 | - |
| Recall@10 | 0.2569 | 0.1508 | FAIL |
| MRR | 0.1864 | 0.1125 | - |
| NDCG@10 | 0.1983 | 0.1191 | - |
| Avg latency (ms) | 3.154 | 16.529 | slower |
| QPS | 317.1 | 60.5 | - |

## Per-system detail

| System | mode | R@1 | R@10 | MRR | NDCG@10 | Total | vs A |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A_float32 | float | 0.1383 | 0.2569 | 0.1864 | 0.1983 | 30.1 MB | 0.0% |
| B_int8 | float | 0.1383 | 0.2569 | 0.1864 | 0.1983 | 13.5 MB | 55.2% |
| C_binary | binary | 0.0367 | 0.0658 | 0.0500 | 0.0511 | 9.4 MB | 68.7% |
| D_full | binary_rerank | 0.0900 | 0.1508 | 0.1125 | 0.1191 | 27.1 MB | 9.8% |

## Duplicate sweep

| dup frac | seen | unique | dedup_ratio | stored | reduction |
| --- | --- | --- | --- | --- | --- |
| 0.00 | 12084 | 12084 | 0.000 | 27.1 MB | -6.2% |
| 0.10 | 13449 | 12084 | 0.101 | 27.1 MB | 4.6% |
| 0.30 | 17274 | 12084 | 0.300 | 27.1 MB | 25.7% |
| 0.50 | 24181 | 12084 | 0.500 | 27.1 MB | 46.9% |
| 0.80 | 60724 | 12084 | 0.801 | 27.1 MB | 78.9% |

## Reliability

- restart_equivalent: True
- integrity_ok: True (25 chunks checked)

## Final decision (plan section 22)

- Storage reduction (D vs A): 9.8% (target >= 40%) -> FAIL
- Quality Recall@10 ratio: 0.587 (target >= 0.90) -> FAIL
- **OVERALL: FAIL**
