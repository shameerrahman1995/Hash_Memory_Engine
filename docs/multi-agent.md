# Multi-agent communication through a shared memory

Can the Hash Memory Engine serve as the **shared memory** that lets many agents
communicate — write findings and retrieve each other's — efficiently? This
benchmark measures it head-to-head against the two standard alternatives.

Reproduce: `python scripts/multiagent_benchmark.py`

## The workload

N agents (default 16) collectively produce a stream of *findings* (default
20,000 writes). Multi-agent output is **redundant** — agents re-derive the same
facts — so a fraction (`--redundancy`, default 0.6) of findings duplicate
content another agent already wrote; the rest are novel. Communication =
writing to a shared store and retrieving relevant findings **by meaning**,
regardless of which agent authored them. *Cross-agent recall@10* measures
exactly that: given a query, does the store return the finding another agent wrote?

## The three designs compared (identical workload)

| Design | What it models | Storage | Cross-agent recall | Read p95 |
|--------|----------------|--------:|:------------------:|---------:|
| **1. Naive (per-agent)** | agents keep private stores, no sharing | 32.9 MB | **0.13** | — (isolated) |
| **2. Shared vector DB (float32)** | the standard approach — Chroma / FAISS / CrewAI / AutoGen / LangGraph memory | 32.9 MB | 0.85 | 1.5 ms |
| **3. Hash Memory Engine** | content-addressed dedup + Zstandard + int8 rerank | **4.5 MB** | **0.86** | 4.4 ms |

![Multi-agent comparison](assets/multiagent.png)

**Reading the result:**

- **Naive memory doesn't work for communication.** With no sharing, an agent
  only finds what *it* wrote — cross-agent recall collapses to ~0.13 (≈1/agents).
  Agents are effectively blind to each other. This is why a *shared* memory is
  needed at all.
- **HME matches the shared vector DB's communication quality** (recall 0.86 vs
  0.85 — statistically equal) **while using ~86% less memory** (4.5 MB vs 32.9 MB).
  Same ability for agents to find each other's knowledge, a fraction of the cost.
- **Idempotent multi-writer:** when 16 agents wrote the *same* consensus finding
  simultaneously, the store kept **1 physical chunk with 16 references, 0 errors,
  and passed `verify()`** — no duplicate storage, no race conditions, no
  coordination needed. Content addressing makes concurrent identical writes safe
  by construction.
- **Write throughput** ≈ 25,000 findings/sec (bulk path, hashing embedder).

## The efficiency grows with agent overlap

The more agents re-derive the same knowledge (the realistic case as a swarm
scales), the larger HME's advantage — because duplicate content collapses to one
physical copy:

| Agent output redundancy | Unique / total findings | HME storage reduction vs shared vector DB |
|:-----------------------:|:-----------------------:|:-----------------------------------------:|
| 0% | 20,000 / 20,000 | **66%** (from int8 + compression alone) |
| 30% | 14,068 / 20,000 | 76% |
| 60% | 8,099 / 20,000 | 86% |
| 90% | 2,010 / 20,000 | **97%** |

Note the 0% row: even with **no** duplicate content, HME is still 66% smaller
than a float32 vector store — that saving comes purely from **int8 vectors +
Zstandard text**. Deduplication then stacks on top as redundancy rises.

## How does this compare to what's used online?

Most agent frameworks give agents a **shared vector store** as memory — e.g.
Chroma or FAISS behind CrewAI, AutoGen, or LangGraph memory; or hosted agent-memory
services (MemGPT/Letta, mem0). Architecturally these are **float32 vector stores
without content-addressed deduplication or text compression** — which is exactly
"Design 2" above. HME adds three things they generally lack:

1. **Content addressing + exact dedup** — identical findings from different agents
   collapse to one physical copy with reference counting (Design 2 stores every copy).
2. **Compressed storage** — Zstandard on the text, int8/binary on the vectors.
3. **Idempotent concurrent writes** — same content → same BLAKE3 id → no
   duplicates and no write conflicts across agents.

So HME is best understood as an **optimisation layer** you put *under* an
agent-memory system: it delivers the same retrieval quality that a shared vector
DB gives (that's what "Design 2" measures), at a fraction of the storage and with
safe multi-writer semantics.

## What this benchmark is and isn't (honesty)

- The **shared-vector-DB storage** is an analytic model of a plain float32 store
  (`n_writes × dim × 4 bytes + raw text`); its **recall is measured** with the
  engine's exact float search — identical to what a float vector DB returns. HME's
  storage and recall are **both measured** from the real engine.
- Uses the **deterministic hashing embedder** for speed and reproducibility. The
  *relative* comparison (dedup, storage, idempotency, cross-agent visibility) is
  embedder-independent; absolute recall would be higher with a semantic embedder
  (see [`results.md`](results.md)), but the ranking of the three designs is unchanged.
- HME is a **shared memory / blackboard, not a message bus.** It has no pub/sub,
  push notification, ordering, or TTL — agents poll `search()`. For real-time
  turn-by-turn signalling, pair it with a queue (Redis/NATS) and use HME for the
  durable, deduplicated knowledge. See the "weak spots" discussion in the README FAQ.

## Bug found and fixed by this benchmark

The concurrency probe initially reported `verify() = False`: concurrent
`ingest` calls from multiple agent threads **raced on the in-memory numpy
indexes** (Sprint 3/4 had made concurrent *reads* safe, but not concurrent
*writes*). Fixed by serialising the write path behind an engine-level write lock
(`HashMemoryEngine._write_lock`); reads stay concurrent. Now regression-tested in
`tests/test_scale_engine.py::test_concurrent_writes_are_safe_and_idempotent`.
