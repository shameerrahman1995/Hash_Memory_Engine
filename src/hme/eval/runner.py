"""The core evaluation runner for the Hash Memory Engine.

Ties the offline pieces together: ingest a BEIR-format corpus into a single
engine, run each of the plan's four systems (A-D) in its retrieval mode,
compute IR metrics + latency + an *honest* storage model, and check the
targets in plan section 22.

The engine content-addresses chunks and collapses exact duplicates, so a
faithful storage comparison must model what a *standard* RAG (no dedup, no
compression) would have stored.  Every emulated number is labelled explicitly
in the returned dicts (see :func:`storage_model`).

numpy + stdlib + hme only.
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import numpy as np

import hme
from hme import Config, HashMemoryEngine
from hme.hashing import chunk_id_for
from hme.normalise import normalise

from .datasets import add_duplicates
from .environment import capture_environment
from .metrics import evaluate_run

__all__ = [
    "ingest_corpus",
    "build_run",
    "SYSTEMS",
    "storage_model",
    "evaluate",
    "duplicate_sweep",
    "reliability_check",
]


# The plan's System A-D, each mapped to an engine retrieval mode plus a
# storage model (dedup / compression / index dtype).  A is the standard-RAG
# baseline; D is the full Hash Memory Engine.
SYSTEMS: List[dict] = [
    {"key": "A_float32", "label": "Float32 baseline", "mode": "float",
     "index_dtype": "float32", "dedup": False, "compress": False},
    {"key": "B_int8", "label": "Int8 quantised", "mode": "float",
     "index_dtype": "int8", "dedup": True, "compress": True},
    {"key": "C_binary", "label": "Binary only", "mode": "binary",
     "index_dtype": "binary", "dedup": True, "compress": True},
    {"key": "D_full", "label": "Full HME", "mode": "binary_rerank",
     "index_dtype": "binary+float", "dedup": True, "compress": True},
]


def ingest_corpus(engine, corpus: dict) -> dict:
    """Ingest every document of ``corpus`` into ``engine``.

    For each ``(doc_id, doc)`` the document BODY text is the content that gets
    hashed / compressed / embedded (``title`` is stored as metadata only, so it
    never affects a chunk's content address).  Ingested with
    ``document_id=doc_id`` and ``source=doc_id``.  Per-document
    :class:`~hme.types.IngestStats` are accumulated into totals.

    A ``cross_doc_collision`` is a document *all* of whose chunks already
    existed in the store (i.e. the whole document deduped into earlier
    content); it is detected via that document's stats
    (``unique_chunks == 0 and chunks_seen > 0``).  Standard BEIR corpora have
    ~0 of these, but the eval surfaces the count so dedup can never silently
    distort retrieval.

    Returns:
        A totals dict with ``docs, chunks_seen, unique_chunks,
        duplicate_chunks, cross_doc_collisions, raw_text_bytes,
        compressed_text_bytes, seconds`` and the raw (uncompressed, per-doc
        UTF-8) ``original_text_bytes`` of everything ingested (used to model a
        no-dedup baseline).
    """
    totals = {
        "docs": 0,
        "chunks_seen": 0,
        "unique_chunks": 0,
        "duplicate_chunks": 0,
        "cross_doc_collisions": 0,
        "raw_text_bytes": 0,          # raw bytes of UNIQUE (stored) chunks
        "compressed_text_bytes": 0,   # compressed bytes of stored chunks
        "original_text_bytes": 0,     # raw bytes of ALL ingested doc text
        "seconds": 0.0,
    }

    start = time.perf_counter()
    for doc_id, doc in corpus.items():
        title = doc.get("title", "") or ""
        text = doc.get("text", "") or ""
        # Content addressing is on the document BODY text, matching the plan's
        # notion that "content" == the document text (its tiny dataset has two
        # docs with identical `text` but different titles and expects them to
        # dedup to one).  The title is kept as chunk metadata only, so it never
        # changes a chunk's content hash.  If a doc has no body, fall back to
        # the title so it still produces a chunk.
        content = text if text.strip() else title
        totals["original_text_bytes"] += len(content.encode("utf-8"))

        stats = engine.ingest_text(
            text=content, source=doc_id, title=title, document_id=doc_id
        )

        totals["docs"] += 1
        totals["chunks_seen"] += stats.chunks_seen
        totals["unique_chunks"] += stats.unique_chunks
        totals["duplicate_chunks"] += stats.duplicate_chunks
        totals["raw_text_bytes"] += stats.raw_text_bytes
        totals["compressed_text_bytes"] += stats.compressed_text_bytes
        totals["seconds"] += stats.seconds

        if stats.chunks_seen > 0 and stats.unique_chunks == 0:
            totals["cross_doc_collisions"] += 1

    totals["seconds"] = time.perf_counter() - start
    return totals


def build_run(engine, queries: dict, mode: str, top_k: int,
              candidates: Optional[int] = None) -> Tuple[dict, List[float]]:
    """Run every query through ``engine`` and aggregate chunk hits to docs.

    Each query is searched with ``candidates = candidates or max(top_k*5, 50)``
    retrieved chunks in the given ``mode``; the per-chunk
    :class:`~hme.types.RetrievalResult`\\s are aggregated to a
    ``{document_id: max(score)}`` mapping (higher score = better; for the
    ``binary`` mode scores are negative Hamming distances, which are still
    higher-is-better).

    Returns:
        ``(run, latencies)`` where ``run`` is ``{qid: {doc_id: score}}`` in the
        BEIR run model and ``latencies`` is the per-query wall time in seconds.
    """
    if candidates is None:
        candidates = max(top_k * 5, 50)

    run: Dict[str, Dict[str, float]] = {}
    latencies: List[float] = []

    for qid, qtext in queries.items():
        t0 = time.perf_counter()
        results = engine.search(qtext, top_k=candidates, mode=mode)
        latencies.append(time.perf_counter() - t0)

        doc_scores: Dict[str, float] = {}
        for r in results:
            score = float(r.score)
            prev = doc_scores.get(r.document_id)
            if prev is None or score > prev:
                doc_scores[r.document_id] = score
        run[qid] = doc_scores

    return run, latencies


def _percentiles(latencies: List[float]) -> dict:
    """Latency summary (seconds): p50/p95/p99, mean and derived QPS."""
    if not latencies:
        return {"count": 0, "p50": 0.0, "p95": 0.0, "p99": 0.0,
                "mean": 0.0, "qps": 0.0}
    arr = np.asarray(latencies, dtype=np.float64)
    mean = float(arr.mean())
    return {
        "count": int(arr.size),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "mean": mean,
        "qps": float(1.0 / mean) if mean > 0 else 0.0,
    }


def storage_model(engine, system: dict, ingest_totals: dict) -> dict:
    """Model the on-disk footprint of ``system`` over the ingested corpus.

    Component bytes follow the plan's storage table.  Because the engine is
    content-addressed (exact dedup) and zstd-compressed, the *only* honest way
    to compare against a standard RAG is to model what that baseline would have
    stored.  ``ingest_totals`` (from :func:`ingest_corpus`) supplies both the
    deduped stored sizes and the counts needed to model duplicates.

    Definitions (``n`` = unique stored chunks, ``dim`` = embedding dim,
    ``bits`` = binary code bits):

      * ``A_float32`` (standard RAG, NO dedup, NO compression):
          - ``text``  = raw stored text scaled by ``chunks_seen/unique`` so
            duplicate chunks are counted as if stored separately.
          - ``index`` = ``chunks_seen * dim * 4`` (float32, every duplicate).
      * ``B_int8`` (dedup + compress, int8 index -- EMULATED):
          - ``text``  = engine compressed_text_bytes (deduped).
          - ``index`` = ``n * dim * 1``  (int8 sizing is *emulated*; the engine
            does not actually quantise to int8).
      * ``C_binary`` (dedup + compress, binary index):
          - ``text``  = engine compressed_text_bytes.
          - ``index`` = ``n * (bits/8)``.
      * ``D_full`` (dedup + compress, binary + float -- the honest full engine):
          - ``text``  = engine compressed_text_bytes.
          - ``index`` = ``n * (bits/8) + n * dim * 4``  (keeps float for rerank).

    ``metadata_bytes`` comes from ``engine.stats()`` in every case.

    Returns:
        ``{text_bytes, index_bytes, metadata_bytes, total_bytes, emulated,
        notes}``.  ``emulated`` is True when any component is a modelled (not
        directly measured) number; ``notes`` explains what was emulated.
    """
    stats = engine.stats()
    dim = int(stats.get("embedding_dim", engine.dim))
    bits = int(stats.get("binary_bits", engine.config.binary_bits))
    nbytes_per_code = bits // 8
    n = int(stats.get("chunk_count", 0))
    metadata_bytes = int(stats.get("metadata_bytes", 0))

    chunks_seen = int(ingest_totals.get("chunks_seen", 0))
    unique = max(int(ingest_totals.get("unique_chunks", 0)), 1)
    compressed = int(ingest_totals.get("compressed_text_bytes", 0))
    raw = int(ingest_totals.get("raw_text_bytes", 0))
    dup_factor = chunks_seen / unique if unique else 1.0

    key = system["key"]
    emulated = False
    notes: List[str] = []

    if key == "A_float32":
        # Standard RAG: store every chunk (including duplicates) uncompressed.
        text_bytes = int(round(raw * dup_factor))
        index_bytes = int(chunks_seen * dim * 4)
        emulated = True
        notes.append(
            "baseline emulates a standard RAG: no dedup and no compression. "
            "text = raw stored bytes * (chunks_seen/unique); "
            "index = chunks_seen * dim * 4 (float32, duplicates counted)."
        )
    elif key == "B_int8":
        text_bytes = compressed
        index_bytes = int(n * dim * 1)
        emulated = True
        notes.append(
            "index_bytes EMULATED: int8 sizing (n*dim*1); the engine does not "
            "actually int8-quantise vectors. text_bytes are the real deduped "
            "zstd-compressed sizes."
        )
    elif key == "C_binary":
        text_bytes = compressed
        index_bytes = int(n * nbytes_per_code)
        notes.append(
            "text_bytes real (deduped, zstd). index_bytes real: n*(bits/8) "
            "packed binary codes."
        )
    elif key == "D_full":
        text_bytes = compressed
        index_bytes = int(n * nbytes_per_code + n * dim * 4)
        notes.append(
            "honest full-engine footprint: deduped zstd text + binary codes "
            "n*(bits/8) + float32 vectors n*dim*4 kept for reranking."
        )
    else:  # pragma: no cover - defensive
        text_bytes = compressed
        index_bytes = int(n * nbytes_per_code)
        notes.append("unknown system key; defaulted to binary sizing.")

    total = int(text_bytes + index_bytes + metadata_bytes)
    return {
        "text_bytes": int(text_bytes),
        "index_bytes": int(index_bytes),
        "metadata_bytes": int(metadata_bytes),
        "total_bytes": total,
        "n_unique_chunks": n,
        "chunks_seen": chunks_seen,
        "emulated": emulated,
        "notes": " ".join(notes),
    }


def _new_engine(config: Config) -> HashMemoryEngine:
    return HashMemoryEngine(config)


def evaluate(config: Config, corpus: dict, queries: dict, qrels: dict,
             systems: List[dict] = SYSTEMS, k_values=(1, 5, 10),
             top_k: int = 10) -> dict:
    """Run the full A-D evaluation on one ingested engine.

    The corpus is ingested ONCE (dedup + compression on) into an in-memory
    engine; each system then re-queries that same store in its own retrieval
    mode.  For every system we compute IR metrics, latency percentiles and the
    :func:`storage_model`.  System A is the baseline; each other system reports
    ``storage_reduction_vs_A`` and ``quality_vs_A`` (its Recall@10 relative to
    A's).

    Returns a single structured report::

        {environment, dataset_stats, ingest,
         systems: {key: {label, mode, metrics, latency, storage,
                         storage_reduction_vs_A, quality_vs_A}},
         targets_check}
    """
    # Force an in-memory, dedup+compress engine for the shared ingest.
    cfg = Config.from_dict({**_config_as_dict(config), "store_dir": ":memory:"})
    engine = _new_engine(cfg)

    environment = capture_environment(engine)
    ingest = ingest_corpus(engine, corpus)

    dataset_stats = {
        "num_docs": len(corpus),
        "num_queries": len(queries),
        "num_qrels": len(qrels),
    }

    results: Dict[str, dict] = {}
    for system in systems:
        run, latencies = build_run(
            engine, queries, mode=system["mode"], top_k=top_k,
            candidates=max(top_k * 5, 50),
        )
        metrics = evaluate_run(qrels, run, k_values=k_values)
        latency = _percentiles(latencies)
        storage = storage_model(engine, system, ingest)
        results[system["key"]] = {
            "label": system["label"],
            "mode": system["mode"],
            "metrics": metrics,
            "latency": latency,
            "storage": storage,
        }

    baseline = results["A_float32"]
    base_total = max(baseline["storage"]["total_bytes"], 1)
    base_recall10 = baseline["metrics"].get("Recall@10", 0.0)
    base_mean_lat = baseline["latency"]["mean"]

    for key, res in results.items():
        total = res["storage"]["total_bytes"]
        res["storage_reduction_vs_A"] = float(1.0 - (total / base_total))
        r10 = res["metrics"].get("Recall@10", 0.0)
        res["quality_vs_A"] = float(r10 / base_recall10) if base_recall10 > 0 else (
            1.0 if r10 == 0.0 else float("inf")
        )

    # Targets vs plan section 22 (comparing the full engine D against A).
    full = results["D_full"]
    d_reduction = full["storage_reduction_vs_A"]
    d_quality = full["quality_vs_A"]
    d_mean_lat = full["latency"]["mean"]
    targets_check = {
        "storage_reduction_vs_A": d_reduction,
        "storage_reduction_target": 0.40,
        "storage_pass": bool(d_reduction >= 0.40),
        "quality_recall10_ratio_vs_A": d_quality,
        "quality_target": 0.90,
        "quality_pass": bool(d_quality >= 0.90),
        "D_mean_latency_s": d_mean_lat,
        "A_mean_latency_s": base_mean_lat,
        "D_faster_than_A": bool(d_mean_lat <= base_mean_lat),
        "overall_pass": bool(d_reduction >= 0.40 and d_quality >= 0.90),
    }

    engine.close()
    return {
        "environment": environment,
        "dataset_stats": dataset_stats,
        "ingest": ingest,
        "systems": results,
        "targets_check": targets_check,
    }


def duplicate_sweep(config: Config, corpus: dict,
                    fractions=(0.0, 0.1, 0.3, 0.5, 0.8)) -> List[dict]:
    """Sweep duplicate fractions to demonstrate exact-dedup savings.

    For each fraction a *fresh* in-memory engine ingests
    ``add_duplicates(corpus, f)``.  We record docs / chunks_seen /
    unique_chunks / dedup_ratio / stored bytes, plus the storage reduction of
    the deduped+compressed store versus a modelled no-dedup, uncompressed size
    (raw chunk bytes counted for every duplicate).

    Returns one dict per fraction, in the order given.
    """
    rows: List[dict] = []
    for f in fractions:
        cfg = Config.from_dict(
            {**_config_as_dict(config), "store_dir": ":memory:"})
        engine = _new_engine(cfg)
        dup_corpus = add_duplicates(corpus, f)
        ingest = ingest_corpus(engine, dup_corpus)
        stats = engine.stats()

        chunks_seen = ingest["chunks_seen"]
        unique = ingest["unique_chunks"]
        dedup_ratio = (ingest["duplicate_chunks"] / chunks_seen
                       if chunks_seen else 0.0)

        stored_total = int(stats.get("total_system_bytes", 0))

        # Modelled no-dedup, uncompressed size: raw stored bytes scaled up so
        # every duplicate chunk is counted separately, plus a float32 index
        # for every chunk seen (what a standard RAG would keep).
        dim = int(stats.get("embedding_dim", engine.dim))
        dup_factor = chunks_seen / unique if unique else 1.0
        no_dedup_text = int(round(ingest["raw_text_bytes"] * dup_factor))
        no_dedup_index = int(chunks_seen * dim * 4)
        no_dedup_total = max(no_dedup_text + no_dedup_index, 1)
        reduction = float(1.0 - (stored_total / no_dedup_total))

        rows.append({
            "fraction": float(f),
            "docs": ingest["docs"],
            "chunks_seen": chunks_seen,
            "unique_chunks": unique,
            "duplicate_chunks": ingest["duplicate_chunks"],
            "cross_doc_collisions": ingest["cross_doc_collisions"],
            "dedup_ratio": float(dedup_ratio),
            "stored_total_bytes": stored_total,
            "no_dedup_modelled_bytes": no_dedup_total,
            "storage_reduction": reduction,
        })
        engine.close()
    return rows


def reliability_check(config: Config, corpus: dict, queries: dict,
                      tmp_dir: str) -> dict:
    """Persist -> reopen -> requery equivalence + compression integrity.

    Builds an on-disk engine in ``tmp_dir``, ingests a subset of the corpus,
    saves it, and reopens it via :meth:`HashMemoryEngine.open`.  Up to five
    queries are re-run in ``float`` mode on both engines and the top-3 document
    orderings must match exactly -> ``restart_equivalent``.

    Compression integrity: for a sample of stored chunk ids the text is
    decompressed via ``metadata.get_text`` and its content address recomputed
    as ``chunk_id_for(normalise(text))``; it must equal the stored chunk id
    (the chunk id *is* BLAKE3 of the normalised text) -> ``integrity_ok``.

    Returns ``{restart_equivalent, integrity_ok, checked, queries_checked}``.
    """
    cfg = Config.from_dict({**_config_as_dict(config), "store_dir": tmp_dir})
    engine = _new_engine(cfg)

    # Ingest a bounded subset to keep the check fast.
    subset_ids = list(corpus.keys())[:200]
    subset = {doc_id: corpus[doc_id] for doc_id in subset_ids}
    ingest_corpus(engine, subset)
    engine.save()

    sample_queries = list(queries.items())[:5]

    def _top3(eng, qtext):
        results = eng.search(qtext, top_k=max(3 * 5, 50), mode="float")
        seen: List[str] = []
        for r in results:
            if r.document_id not in seen:
                seen.append(r.document_id)
            if len(seen) == 3:
                break
        return seen

    before = {qid: _top3(engine, qtext) for qid, qtext in sample_queries}

    engine.close()
    reopened = HashMemoryEngine.open(tmp_dir)
    after = {qid: _top3(reopened, qtext) for qid, qtext in sample_queries}

    restart_equivalent = all(before[qid] == after[qid] for qid, _ in sample_queries)

    # Compression integrity on a sample of stored chunks.
    integrity_ok = True
    checked = 0
    algorithm = reopened.config.hash_algorithm
    for record in reopened.metadata.iter_chunks():
        if checked >= 25:
            break
        text = reopened.metadata.get_text(record.chunk_id, reopened.compressor)
        recomputed = chunk_id_for(normalise(text), algorithm)
        if recomputed != record.chunk_id:
            integrity_ok = False
        checked += 1

    reopened.close()
    return {
        "restart_equivalent": bool(restart_equivalent),
        "integrity_ok": bool(integrity_ok),
        "checked": checked,
        "queries_checked": len(sample_queries),
    }


def _config_as_dict(config: Config) -> dict:
    """Serialise a Config to a plain dict of its dataclass fields."""
    from dataclasses import asdict
    return asdict(config)
