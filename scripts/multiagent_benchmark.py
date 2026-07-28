"""Multi-agent communication benchmark.

Simulates N agents that COMMUNICATE through a shared memory: each agent writes
"findings" and retrieves other agents' findings by meaning. Multi-agent output
is highly redundant (agents re-derive the same facts), which is exactly the
regime where content-addressed dedup pays off.

Three shared-memory designs are compared on the *identical* workload:

  1. NAIVE          — every agent keeps its OWN private store (no sharing). A
                      query only sees the asking agent's memory.
  2. SHARED-VECTOR  — one shared float32 vector store, NO content dedup, NO
                      compression.  This models the standard "vector DB as
                      shared agent memory" used by agent frameworks
                      (Chroma / FAISS / CrewAI / AutoGen / LangGraph memory).
  3. HME            — this project: one shared, content-addressed store with
                      exact dedup + Zstandard + int8 rerank.

We measure, on the same data:
  * total storage (MB) — the memory/cost footprint,
  * cross-agent recall@k — can an agent retrieve what ANOTHER agent wrote,
  * write throughput and concurrent-write correctness (idempotency),
  * read latency p50/p95/p99.

The SHARED-VECTOR storage is an honest analytic model of a plain float32 store
(n_writes * dim * 4 bytes + raw text); its RECALL is measured with the engine's
exact float search (identical to what a float vector DB returns). HME's storage
and recall are BOTH measured from the real engine.  Run:

    python scripts/multiagent_benchmark.py
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(_ROOT, "src"))

from hme import HashMemoryEngine, Config
from hme.eval.metrics import recall_at_k
from hme.eval.environment import capture_environment


def build_workload(n_facts, n_agents, total_writes, redundancy, seed=0):
    """Generate a redundant multi-agent write log.

    Returns (writes, agent_facts, queries, qrels):
      writes      : list of (agent_id, doc_id, fact_id, text)
      agent_facts : dict agent_id -> set(fact_id) it wrote (for naive recall)
      queries     : dict qid -> (text, asking_agent)
      qrels       : dict qid -> {fact_id: 1}   (gold fact for the query)
    """
    rng = random.Random(seed)
    # A novel finding gets a brand-new fact id (unique content); a redundant
    # finding re-derives one already written by some agent (duplicate content).
    # So `redundancy` really controls how much content collapses under dedup.
    facts = {}
    fact_ids = []          # parallel list for O(1) random re-derivation
    writes = []
    agent_facts = {a: set() for a in range(n_agents)}
    next_fact = 0
    for w in range(total_writes):
        agent = rng.randrange(n_agents)
        if fact_ids and rng.random() < redundancy:
            fact_id = rng.choice(fact_ids)             # re-derived (duplicate)
        else:
            fact_id = next_fact
            next_fact += 1
            facts[fact_id] = (f"needle{fact_id} " * 6
                              + f"novel finding {fact_id} in the shared knowledge base")
            fact_ids.append(fact_id)
        doc_id = f"a{agent}-w{w}"
        writes.append((agent, doc_id, fact_id, facts[fact_id]))
        agent_facts[agent].add(fact_id)

    # Queries: sample facts that were actually written, asked by a random agent.
    written = sorted({fid for (_a, _d, fid, _t) in writes})
    q_sample = written if len(written) <= 300 else rng.sample(written, 300)
    queries, qrels = {}, {}
    for i, fid in enumerate(q_sample):
        qid = f"q{i}"
        queries[qid] = (f"needle{fid}", rng.randrange(n_agents))
        qrels[qid] = {fid: 1}
    return writes, agent_facts, queries, qrels, facts


def _latency_stats(ms):
    a = np.asarray(ms, dtype=np.float64)
    return {"mean": float(a.mean()), "p50": float(np.percentile(a, 50)),
            "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99))}


def run(args):
    writes, agent_facts, queries, qrels, facts = build_workload(
        args.facts, args.agents, args.writes, args.redundancy, args.seed)

    env = capture_environment()
    print("=" * 78)
    print("MULTI-AGENT COMMUNICATION BENCHMARK")
    print("=" * 78)
    print(f"  agents={args.agents}  total writes={args.writes}  "
          f"distinct facts written={len({w[2] for w in writes})}  "
          f"redundancy={args.redundancy}")
    print(f"  embedder=hashing (deterministic/offline)  queries={len(queries)}")

    # ---- Build the shared HME store (dedup + compression + int8) ----
    cfg = Config(store_dir=":memory:", embedding_backend="hashing",
                 rerank_backend="int8", chunk_size=400, chunk_overlap=0,
                 first_stage_candidates=100)
    engine = HashMemoryEngine(cfg)
    t0 = time.perf_counter()
    stats = engine.ingest_documents(
        ((doc_id, f"agent{agent}", text) for (agent, doc_id, fid, text) in writes),
        batch_size=20000)
    ingest_s = time.perf_counter() - t0
    engine.finalize()
    write_qps = args.writes / ingest_s if ingest_s else 0.0
    dim = engine.dim
    hme_stats = engine.stats()

    # map each retrieved chunk back to the fact it expresses (via needle in text)
    # Build a run for the shared store: query -> {fact_id: score} using top-k.
    def shared_run(mode):
        run_d, lat = {}, []
        for qid, (qtext, _asker) in queries.items():
            t = time.perf_counter()
            res = engine.search(qtext, top_k=args.top_k, mode=mode)
            lat.append((time.perf_counter() - t) * 1000)
            scores = {}
            for r in res:
                # recover fact id from the needle token in the chunk text
                tok = r.text.split()[0]                # "needleNNN"
                if tok.startswith("needle"):
                    fid = int(tok[len("needle"):])
                    scores[fid] = max(scores.get(fid, -1e9), r.score)
            run_d[qid] = scores
        return run_d, _latency_stats(lat)

    float_run, float_lat = shared_run("float")           # == shared vector DB recall
    hme_run, hme_lat = shared_run("binary_rerank")        # == HME recall

    shared_float_recall = recall_at_k(qrels, float_run, args.top_k)
    hme_recall = recall_at_k(qrels, hme_run, args.top_k)

    # ---- Naive (no sharing): a query only sees its asking agent's memory ----
    naive_hits = 0
    for qid, (qtext, asker) in queries.items():
        gold = next(iter(qrels[qid]))
        if gold in agent_facts[asker]:
            naive_hits += 1
    naive_recall = naive_hits / len(queries)

    # ---- Storage models ----
    raw_text = sum(len(t.encode("utf-8")) for (_a, _d, _f, t) in writes)
    n_writes = len(writes)
    # Naive & shared-vector both store EVERY write's float vector + raw text (no dedup).
    shared_vector_bytes = n_writes * dim * 4 + raw_text
    naive_bytes = shared_vector_bytes            # same footprint; differs only in recall
    hme_bytes = hme_stats["total_system_bytes"]
    unique_chunks = hme_stats["chunk_count"]

    # ---- Concurrent-write correctness (idempotency under many agents) ----
    conc = concurrency_probe(args)

    # ---- Report ----
    def mb(b): return b / 1e6
    print("\n" + "=" * 90)
    print("DESIGN COMPARISON (same workload)")
    print("=" * 90)
    print("%-28s | %-12s | %-16s | %-10s | %s"
          % ("Design", "Storage", "vs shared-vector", "x-agent R@%d" % args.top_k, "read p95 ms"))
    print("-" * 90)
    print("%-28s | %-12s | %-16s | %-10.3f | %s"
          % ("1. Naive (per-agent, no share)", f"{mb(naive_bytes):.1f} MB",
             "same", naive_recall, "n/a (isolated)"))
    print("%-28s | %-12s | %-16s | %-10.3f | %.2f"
          % ("2. Shared vector DB (float32)", f"{mb(shared_vector_bytes):.1f} MB",
             "baseline", shared_float_recall, float_lat["p95"]))
    red = 100 * (1 - hme_bytes / shared_vector_bytes) if shared_vector_bytes else 0
    print("%-28s | %-12s | %-16s | %-10.3f | %.2f"
          % ("3. HME (dedup+zstd+int8)", f"{mb(hme_bytes):.1f} MB",
             f"{red:.0f}% smaller", hme_recall, hme_lat["p95"]))
    print("-" * 90)
    print(f"  writes: {n_writes} total -> {unique_chunks} unique chunks stored "
          f"(dedup ratio {stats.dedup_ratio:.2f}); write throughput {write_qps:,.0f} findings/s")
    print(f"  quality retention (HME vs shared-vector recall): "
          f"{100*hme_recall/shared_float_recall if shared_float_recall else 0:.1f}%")
    print("\n  CONCURRENT WRITES (idempotency): %d agents each wrote the SAME finding "
          "simultaneously ->" % conc["threads"])
    print(f"    physical chunks stored = {conc['unique']} (expected 1)   "
          f"references = {conc['refs']}   errors = {conc['errors']}   "
          f"store verify ok = {conc['verify_ok']}")

    report = {
        "environment": env,
        "workload": {"agents": args.agents, "total_writes": n_writes,
                     "distinct_facts": len({w[2] for w in writes}),
                     "redundancy": args.redundancy, "unique_chunks": unique_chunks,
                     "dedup_ratio": stats.dedup_ratio, "write_qps": write_qps},
        "designs": {
            "naive": {"storage_bytes": naive_bytes, "cross_agent_recall": naive_recall},
            "shared_vector_float32": {"storage_bytes": shared_vector_bytes,
                                       "cross_agent_recall": shared_float_recall,
                                       "read_latency_ms": float_lat},
            "hme": {"storage_bytes": hme_bytes, "cross_agent_recall": hme_recall,
                    "read_latency_ms": hme_lat, "storage_reduction_vs_shared": red / 100.0,
                    "quality_retention": (hme_recall / shared_float_recall
                                          if shared_float_recall else 0.0)},
        },
        "concurrency": conc,
        "redundancy_sweep": redundancy_sweep(args),
    }
    os.makedirs(os.path.join(_ROOT, "results"), exist_ok=True)
    out = args.out or os.path.join(_ROOT, "results", "multiagent.json")
    with open(out, "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"\n  redundancy sweep (storage reduction vs shared-vector as agent overlap rises):")
    for row in report["redundancy_sweep"]:
        print(f"    redundancy {row['redundancy']:.0%}  ->  HME {row['reduction']:.0%} smaller "
              f"({row['unique']}/{row['total']} unique)")
    print(f"\n  Wrote report -> {out}")
    return 0


def concurrency_probe(args):
    """Many agents write the SAME finding at once -> exactly one physical copy."""
    cfg = Config(store_dir=":memory:", embedding_backend="hashing", rerank_backend="int8")
    engine = HashMemoryEngine(cfg)
    same_text = "shared consensus fact all agents agree on: the meeting is at noon"
    errors = []

    def agent_write(a):
        try:
            engine.ingest_text(same_text, source=f"agent{a}", document_id=f"agent{a}")
        except Exception as exc:  # pragma: no cover
            errors.append(repr(exc))

    with ThreadPoolExecutor(max_workers=args.agents) as ex:
        list(ex.map(agent_write, range(args.agents)))
    engine.finalize()
    from hme.hashing import chunk_id_for
    from hme.normalise import normalise
    cid = chunk_id_for(normalise(same_text))
    return {"threads": args.agents, "unique": engine.stats()["chunk_count"],
            "refs": engine.metadata.chunk_refcount(cid), "errors": len(errors),
            "verify_ok": engine.verify()["ok"]}


def redundancy_sweep(args):
    rows = []
    for r in (0.0, 0.3, 0.6, 0.9):
        writes, *_ = build_workload(args.facts, args.agents, args.writes, r, args.seed)
        cfg = Config(store_dir=":memory:", embedding_backend="hashing",
                     rerank_backend="int8", chunk_size=400, chunk_overlap=0)
        eng = HashMemoryEngine(cfg)
        st = eng.ingest_documents(
            ((d, f"agent{a}", t) for (a, d, f, t) in writes), batch_size=20000)
        eng.finalize()
        dim = eng.dim
        raw = sum(len(t.encode()) for (_a, _d, _f, t) in writes)
        shared = len(writes) * dim * 4 + raw
        hme = eng.stats()["total_system_bytes"]
        rows.append({"redundancy": r, "total": len(writes),
                     "unique": eng.stats()["chunk_count"],
                     "reduction": 1 - hme / shared if shared else 0.0})
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description="Multi-agent communication benchmark.")
    p.add_argument("--agents", type=int, default=16)
    p.add_argument("--writes", type=int, default=20000, help="total findings across all agents")
    p.add_argument("--facts", type=int, default=4000, help="distinct canonical facts")
    p.add_argument("--redundancy", type=float, default=0.6, help="fraction of re-derived findings")
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    return run(p.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
