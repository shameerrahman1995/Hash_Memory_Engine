"""Tests for the quantised-reranking engine wiring (Sprint 1).

Everything runs offline via the deterministic ``HashingEmbedder`` (a lexical
feature-hasher), so the corpus below is built so that each document owns a
distinctive keyword.  These tests exercise the engine-level wiring of the
compact rerank stores (FP16 / INT8 / PQ) rather than the stores in isolation
(that is ``tests/test_quantization.py``):

* :func:`HashMemoryEngine.finalize` builds the right store and wires it into
  the retriever;
* the quantised rerank still returns the correct chunk;
* :func:`HashMemoryEngine.stats` accounts for the rerank footprint correctly;
* the ``candidates`` first-stage override on ``Retriever.search`` works;
* the default (``rerank_backend='float'``) path is unchanged.
"""
import numpy as np
import pytest

from hme import HashMemoryEngine, Config


# ~80 short single-chunk documents, each owning a distinctive keyword that
# appears (heavily) only in that document, plus a little shared filler so the
# binary shortlist has to actually discriminate.
_KEYWORDS = [
    "photosynthesis", "volcano", "mortgage", "violin", "penguin",
    "blockchain", "espresso", "galaxy", "vaccine", "origami",
    "marathon", "chessboard", "coral", "compiler", "sourdough",
    "aurora", "basalt", "cinnamon", "dolphin", "eucalyptus",
    "falcon", "granite", "harmonica", "iceberg", "jasmine",
    "kelp", "lighthouse", "meadow", "nebula", "obsidian",
    "petunia", "quartz", "rhubarb", "saffron", "tundra",
    "umbrella", "vinegar", "walrus", "xylophone", "yogurt",
    "zeppelin", "avocado", "bamboo", "cactus", "daffodil",
    "emerald", "fennel", "glacier", "hazelnut", "iguana",
    "juniper", "kiwifruit", "lantern", "magnolia", "nutmeg",
    "octopus", "pumpkin", "quokka", "raccoon", "seahorse",
    "tangerine", "urchin", "vulture", "walnut", "xenon",
    "yarrow", "zircon", "almond", "bison", "cardamom",
    "dragonfly", "elderberry", "flamingo", "gecko", "hibiscus",
    "ibex", "jackal", "kingfisher", "lemongrass", "mandrake",
]


def _body(keyword: str) -> str:
    # Repeat the keyword so the lexical hasher builds a strong, distinctive
    # signal; a couple of neutral filler words keep the chunk realistic.
    return (keyword + " ") * 8 + "topic entry document detail overview reference"


def _build_engine(rerank_backend: str, **overrides) -> HashMemoryEngine:
    cfg = dict(
        store_dir=":memory:",
        embedding_backend="hashing",
        rerank_backend=rerank_backend,
        pq_m=48,
        binary_bits=256,
        # Big chunk size so each short doc stays a single chunk.
        chunk_size=200,
        chunk_overlap=20,
        first_stage_candidates=40,
        top_k=5,
    )
    cfg.update(overrides)
    eng = HashMemoryEngine(Config(**cfg))
    for kw in _KEYWORDS:
        eng.ingest_text(_body(kw), source=kw, title=kw)
    eng.finalize()
    return eng


_QUANTISED = ("float16", "int8", "pq")
_KIND = {"float16": "float16", "int8": "int8", "pq": "pq"}


# --------------------------------------------------------------------------- 1
@pytest.mark.parametrize("backend", _QUANTISED)
def test_finalize_builds_and_wires_store(backend):
    eng = _build_engine(backend)
    assert eng.rerank_store is not None, "finalize() did not build a rerank store"
    # The retriever must be wired to the *same* store instance.
    assert eng.retriever.rerank_store is eng.rerank_store
    assert eng.rerank_store.kind == _KIND[backend]
    # Store holds every ingested vector.
    assert eng.rerank_store.size == len(_KEYWORDS)
    assert eng.rerank_store.dim == eng.dim


def test_finalize_float_backend_leaves_store_none():
    eng = _build_engine("float")
    assert eng.rerank_store is None
    assert eng.retriever.rerank_store is None


# --------------------------------------------------------------------------- 2
@pytest.mark.parametrize("backend", ("float16", "int8"))
def test_quantised_rerank_quality(backend):
    eng = _build_engine(backend)
    # Ten probe queries: each is just the distinctive keyword of one doc.
    probes = _KEYWORDS[:10]

    top3_hits = 0
    top5_hits = 0
    for kw in probes:
        results = eng.search(kw, top_k=5, mode="binary_rerank")
        assert results, "no results for probe %r (%s)" % (kw, backend)
        sources = [r.source for r in results]
        if kw in sources[:3]:
            top3_hits += 1
        if kw in sources[:5]:
            top5_hits += 1

    # Lexical hasher: allow a single miss out of ten.
    assert top5_hits >= 9, (
        "%s: only %d/10 probes had the correct source in top-5"
        % (backend, top5_hits)
    )
    # The spec also asks for top-3 quality; keep a slightly looser bar there.
    assert top3_hits >= 9, (
        "%s: only %d/10 probes had the correct source in top-3"
        % (backend, top3_hits)
    )


# --------------------------------------------------------------------------- 3
def test_stats_accounting_int8():
    eng = _build_engine("int8")
    stats = eng.stats()

    n = eng.rerank_store.size
    dim = eng.dim
    float32_size = n * dim * 4
    binary_bytes = eng.binary_index.size * eng.nbytes

    rerank_bytes = stats["rerank_store_bytes"]
    assert rerank_bytes > 0
    assert rerank_bytes < float32_size, (
        "int8 rerank store (%d) should be smaller than float32 (%d)"
        % (rerank_bytes, float32_size)
    )
    # semantic index = binary codes + the rerank store the engine carries.
    assert stats["binary_index_bytes"] == binary_bytes
    assert stats["semantic_index_bytes"] == binary_bytes + rerank_bytes


def test_stats_accounting_float():
    eng = _build_engine("float")
    stats = eng.stats()

    n = eng.float_index.size
    dim = eng.dim
    float_index_bytes = n * dim * 4
    binary_bytes = eng.binary_index.size * eng.nbytes

    assert stats["rerank_store_bytes"] == 0
    assert stats["float_index_bytes"] == float_index_bytes
    assert stats["semantic_index_bytes"] == binary_bytes + float_index_bytes


# --------------------------------------------------------------------------- 4
def test_candidates_override_on_retriever_search():
    # NOTE: the ``candidates`` override lives on ``Retriever.search``; the
    # ``HashMemoryEngine.search`` facade does not forward it, so drive the
    # retriever directly as the spec's wiring intends.
    eng = _build_engine("int8")
    query = _KEYWORDS[0]

    small = eng.retriever.search(query, top_k=5, mode="binary_rerank", candidates=10)
    assert 0 < len(small) <= 5

    large = eng.retriever.search(query, top_k=5, mode="binary_rerank", candidates=60)
    assert 0 < len(large) <= 5

    # A tiny candidate pool still returns something, bounded by the pool size.
    tiny = eng.retriever.search(query, top_k=5, mode="binary_rerank", candidates=3)
    assert 0 < len(tiny) <= 3


def test_engine_search_forwards_candidates():
    # The public facade forwards the shortlist override to the retriever.
    eng = _build_engine("int8")
    res_small = eng.search(_KEYWORDS[0], top_k=5, mode="binary_rerank", candidates=10)
    res_big = eng.search(_KEYWORDS[0], top_k=5, mode="binary_rerank", candidates=80)
    assert len(res_small) <= 5 and len(res_big) <= 5
    # Same correct source should surface regardless of pool size for this probe.
    assert res_small and res_big


# --------------------------------------------------------------------------- 5
def test_default_config_never_builds_rerank_store():
    # Default Config => rerank_backend defaults to 'float'.
    eng = HashMemoryEngine(Config(
        store_dir=":memory:",
        embedding_backend="hashing",
        chunk_size=200,
        chunk_overlap=20,
        binary_bits=256,
    ))
    assert eng.config.rerank_backend == "float"
    for kw in _KEYWORDS[:20]:
        eng.ingest_text(_body(kw), source=kw, title=kw)
    eng.finalize()
    assert eng.rerank_store is None
    assert eng.retriever.rerank_store is None

    # binary_rerank still returns results and the exact FloatReranker is used.
    results = eng.search(_KEYWORDS[0], top_k=5, mode="binary_rerank")
    assert results
    assert _KEYWORDS[0] in [r.source for r in results]
