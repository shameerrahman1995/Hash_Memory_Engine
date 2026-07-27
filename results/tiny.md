# Hash Memory Engine — Evaluation Report: `tiny`

## Environment

- CPU: Apple M1 Pro (8 cores)
- RAM: 16.0 GB
- OS: macOS-26.5.2-arm64-arm-64bit
- Python: 3.9.6, numpy 2.0.2, blake3 1.0.9, zstandard 0.25.0
- Embedder: hashing (dim=384, binary_bits=256)

## Dataset

- docs: 4, queries: 3, qrels: 3
- ingest: 4 chunks seen, 3 unique, 1 duplicate chunks, 1 cross-doc collisions, 0.031s

## Results (Standard RAG A vs Full HME D)

| Metric | Standard RAG (A) | Hash Memory Engine (D) | Pass/Fail |
| --- | --- | --- | --- |
| Total storage | 6.4 KB | 5.0 KB | FAIL |
| Recall@1 | 0.6667 | 0.6667 | - |
| Recall@5 | 1.0000 | 1.0000 | - |
| Recall@10 | 1.0000 | 1.0000 | PASS |
| MRR | 0.8333 | 0.8333 | - |
| NDCG@10 | 0.8770 | 0.8770 | - |
| Avg latency (ms) | 0.399 | 0.829 | slower |
| QPS | 2504.8 | 1206.4 | - |

## Per-system detail

| System | mode | R@1 | R@10 | MRR | NDCG@10 | Total | vs A |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A_float32 | float | 0.6667 | 1.0000 | 0.8333 | 0.8770 | 6.4 KB | 0.0% |
| B_int8 | float | 0.6667 | 1.0000 | 0.8333 | 0.8770 | 1.5 KB | 76.7% |
| C_binary | binary | 0.6667 | 1.0000 | 0.7778 | 0.8333 | 480 B | 92.7% |
| D_full | binary_rerank | 0.6667 | 1.0000 | 0.8333 | 0.8770 | 5.0 KB | 22.9% |

## Duplicate sweep

| dup frac | seen | unique | dedup_ratio | stored | reduction |
| --- | --- | --- | --- | --- | --- |
| 0.00 | 4 | 3 | 0.250 | 5.0 KB | 20.6% |
| 0.10 | 4 | 3 | 0.250 | 5.0 KB | 20.6% |
| 0.30 | 5 | 3 | 0.400 | 5.0 KB | 36.5% |
| 0.50 | 8 | 3 | 0.625 | 5.0 KB | 60.3% |
| 0.80 | 20 | 3 | 0.850 | 5.0 KB | 84.1% |

## Reliability

- restart_equivalent: True
- integrity_ok: True (3 chunks checked)

## Final decision (plan section 22)

- Storage reduction (D vs A): 22.9% (target >= 40%) -> FAIL
- Quality Recall@10 ratio: 1.000 (target >= 0.90) -> PASS
- **OVERALL: FAIL**
