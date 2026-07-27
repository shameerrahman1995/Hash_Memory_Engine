"""LlamaIndex retriever adapter (optional).

Exposes a :class:`HashMemoryEngine` as a LlamaIndex ``BaseRetriever`` so it can
be used as the retrieval component of a LlamaIndex query engine.

Optional dependency
-------------------
``llama-index`` (specifically ``llama_index.core``) is imported **lazily** inside
:func:`make_llamaindex_retriever`. This module therefore imports cleanly even
when LlamaIndex is not installed. The retriever class is defined *inside* the
factory because it must subclass ``llama_index.core.retrievers.BaseRetriever``,
which only exists once LlamaIndex is importable.

Install with::

    pip install llama-index-core       # or the full  pip install llama-index

Usage
-----
::

    from hme import HashMemoryEngine, Config
    from adapters.llamaindex_adapter import make_llamaindex_retriever

    engine = HashMemoryEngine(Config(embedding_backend="hashing"))
    engine.ingest_text("BLAKE3 is a fast cryptographic hash.", source="doc1")

    retriever = make_llamaindex_retriever(engine, top_k=5)
    nodes = retriever.retrieve("What is BLAKE3?")
    for n in nodes:
        print(n.score, n.node.get_content()[:80])
"""
from __future__ import annotations

from typing import List, Optional

from hme.pipeline import HashMemoryEngine


def _require_llamaindex():
    """Import LlamaIndex core pieces or raise a clear, actionable error."""
    try:
        from llama_index.core.retrievers import BaseRetriever
        from llama_index.core.schema import (
            NodeWithScore,
            QueryBundle,
            TextNode,
        )
    except ImportError as exc:  # pragma: no cover - depends on env
        raise RuntimeError(
            "The LlamaIndex adapter requires 'llama-index-core'. Install it with "
            "`pip install llama-index-core` (or `pip install llama-index`)."
        ) from exc
    return BaseRetriever, NodeWithScore, QueryBundle, TextNode


def make_llamaindex_retriever(
    engine: HashMemoryEngine,
    top_k: Optional[int] = None,
    mode: Optional[str] = None,
):
    """Return a LlamaIndex ``BaseRetriever`` backed by ``engine``.

    Parameters
    ----------
    engine:
        The :class:`HashMemoryEngine` to query.
    top_k:
        Number of results to return (defaults to the engine config).
    mode:
        Retrieval mode: ``"float"`` | ``"binary"`` | ``"binary_rerank"``
        (defaults to the engine config).
    """
    BaseRetriever, NodeWithScore, QueryBundle, TextNode = _require_llamaindex()

    class HashMemoryRetriever(BaseRetriever):
        """LlamaIndex retriever that delegates to a HashMemoryEngine."""

        def __init__(self, engine, top_k=None, mode=None):
            self._engine = engine
            self._top_k = top_k
            self._mode = mode
            super().__init__()

        def _retrieve(self, query_bundle) -> List["NodeWithScore"]:
            # Accept either a QueryBundle or a bare string, for convenience.
            query_str = getattr(query_bundle, "query_str", query_bundle)
            results = self._engine.search(
                query_str, top_k=self._top_k, mode=self._mode
            )
            nodes = []
            for r in results:
                node = TextNode(
                    text=r.text,
                    id_=r.chunk_id,
                    metadata={
                        "source": r.source,
                        "title": r.title,
                        "position": r.position,
                        "document_id": r.document_id,
                    },
                )
                nodes.append(NodeWithScore(node=node, score=float(r.score)))
            return nodes

    return HashMemoryRetriever(engine, top_k=top_k, mode=mode)
