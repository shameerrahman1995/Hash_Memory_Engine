"""End-to-end retrieval tests across all three modes (SPEC Phase 6).

All offline via the deterministic HashingEmbedder.  The HashingEmbedder scores
on word unigram/bigram overlap, so documents are crafted with distinctive,
non-overlapping keyword vocabularies and queries reuse those keywords.
"""
import numpy as np
import pytest

from hme import HashMemoryEngine, Config


# Fifteen short, single-chunk documents each built around a distinctive topic
# vocabulary.  The `key` is a word that appears (heavily) only in that document.
CORPUS = [
    ("photosynthesis", "photosynthesis chloroplast sunlight leaf carbon dioxide oxygen glucose plant green"),
    ("volcano", "volcano magma lava eruption crater molten rock ash basalt tectonic"),
    ("mortgage", "mortgage lender interest principal amortization escrow loan borrower property refinance"),
    ("violin", "violin bow strings orchestra concerto vibrato cello fingerboard rosin classical"),
    ("penguin", "penguin antarctica flightless colony ice waddle huddle krill emperor chick"),
    ("blockchain", "blockchain ledger cryptographic hash consensus decentralized token mining node wallet"),
    ("espresso", "espresso crema grind tamp portafilter barista roast beans machine caffeine"),
    ("galaxy", "galaxy spiral nebula starlight cosmos supernova redshift telescope andromeda gravitational"),
    ("vaccine", "vaccine antigen immunity antibody dose inoculation pathogen immune adjuvant booster"),
    ("origami", "origami folding crane paper crease valley mountain fold japanese sculpture geometric"),
    ("marathon", "marathon runner endurance pace hydration stride finish kilometer training stamina"),
    ("chess", "chess pawn knight bishop rook queen checkmate gambit endgame strategy"),
    ("coral", "coral reef polyp bleaching symbiotic zooxanthellae ocean calcium barrier lagoon"),
    ("compiler", "compiler lexer parser tokenizer syntax bytecode optimization semantic linker abstract"),
    ("sourdough", "sourdough starter fermentation gluten crumb crust yeast bacteria hydration proofing"),
]

QUERIES = [
    ("photosynthesis", "how do plants convert sunlight into glucose using chloroplast"),
    ("volcano", "molten magma erupting from a crater as lava and ash"),
    ("mortgage", "borrower paying interest and principal on a property loan"),
    ("blockchain", "decentralized cryptographic ledger with consensus mining and tokens"),
    ("penguin", "flightless antarctic bird that huddles in an icy colony"),
    ("compiler", "a lexer and parser turning syntax into bytecode via a tokenizer"),
]


def _build_engine():
    eng = HashMemoryEngine(Config(
        store_dir=":memory:",
        embedding_backend="hashing",
        # Big chunk size so each short doc stays a single chunk.
        chunk_size=200,
        chunk_overlap=20,
        # Wider binary codes preserve enough of the cosine geometry that the
        # approximate Hamming stage keeps the correct source in the top-k.
        binary_bits=1024,
        first_stage_candidates=15,
        top_k=5,
    ))
    for key, body in CORPUS:
        # Repeat the body to strengthen the keyword signal for the hasher.
        eng.ingest_text((body + " ") * 3, source=key, title=key)
    eng.finalize()
    return eng


def test_all_modes_return_correct_source_in_top_k():
    eng = _build_engine()
    for key, query in QUERIES:
        for mode in ("float", "binary", "binary_rerank"):
            results = eng.search(query, top_k=5, mode=mode)
            assert results, "no results for %r in mode %s" % (query, mode)
            sources = [r.source for r in results]
            assert key in sources, (
                "expected source %r in top-5 for query %r (mode %s); got %s"
                % (key, query, mode, sources)
            )


def test_result_text_is_decompressed_original():
    eng = _build_engine()
    results = eng.search(QUERIES[0][1], top_k=3, mode="float")
    top = results[0]
    assert top.source == QUERIES[0][0]
    # Decompressed text is real content, not a hash.
    assert "photosynthesis" in top.text
    assert isinstance(top.score, float)


def test_scores_descending_for_float_modes():
    eng = _build_engine()
    for mode in ("float", "binary_rerank"):
        results = eng.search(QUERIES[3][1], top_k=5, mode=mode)
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)


def _recall_at_k(eng, mode, k):
    """Fraction of queries whose correct source appears in top-k."""
    hits = 0
    for key, query in QUERIES:
        sources = [r.source for r in eng.search(query, top_k=k, mode=mode)]
        if key in sources:
            hits += 1
    return hits / len(QUERIES)


def test_binary_rerank_recall_at_least_binary():
    eng = _build_engine()
    # Small k makes the approximate binary stage more likely to miss, so the
    # exact float rerank should recover at least as many correct sources.
    k = 3
    binary_recall = _recall_at_k(eng, "binary", k)
    rerank_recall = _recall_at_k(eng, "binary_rerank", k)
    assert rerank_recall >= binary_recall
    # The two-stage pipeline should be strong on this crafted set.
    assert rerank_recall >= 0.8
