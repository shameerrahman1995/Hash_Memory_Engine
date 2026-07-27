"""LangChain retriever adapter (optional).

Exposes a :class:`HashMemoryEngine` as a LangChain ``BaseRetriever`` so it can be
dropped into LangChain chains, ``RetrievalQA``, LCEL pipelines, etc.

Optional dependency
-------------------
``langchain`` (specifically ``langchain_core``) is imported **lazily** inside
:func:`make_langchain_retriever`. This module therefore imports cleanly even
when LangChain is not installed. The retriever class is defined *inside* the
factory because it must subclass ``langchain_core.retrievers.BaseRetriever``,
which only exists once LangChain is importable.

Install with::

    pip install langchain-core        # or a full  pip install langchain

Usage
-----
::

    from hme import HashMemoryEngine, Config
    from adapters.langchain_adapter import make_langchain_retriever

    engine = HashMemoryEngine(Config(embedding_backend="hashing"))
    engine.ingest_text("BLAKE3 is a fast cryptographic hash.", source="doc1")

    retriever = make_langchain_retriever(engine, top_k=5)
    docs = retriever.invoke("What is BLAKE3?")
    for d in docs:
        print(d.metadata["source"], d.page_content[:80])
"""
from __future__ import annotations

from typing import List, Optional

from hme.pipeline import HashMemoryEngine


def _require_langchain():
    """Import LangChain core pieces or raise a clear, actionable error."""
    try:
        from langchain_core.retrievers import BaseRetriever
        from langchain_core.documents import Document
        from langchain_core.callbacks import CallbackManagerForRetrieverRun
    except ImportError as exc:  # pragma: no cover - depends on env
        raise RuntimeError(
            "The LangChain adapter requires 'langchain-core'. Install it with "
            "`pip install langchain-core` (or `pip install langchain`)."
        ) from exc
    return BaseRetriever, Document, CallbackManagerForRetrieverRun


def make_langchain_retriever(
    engine: HashMemoryEngine,
    top_k: Optional[int] = None,
    mode: Optional[str] = None,
):
    """Return a LangChain ``BaseRetriever`` backed by ``engine``.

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
    BaseRetriever, Document, CallbackManagerForRetrieverRun = _require_langchain()

    class HashMemoryRetriever(BaseRetriever):
        """LangChain retriever that delegates to a HashMemoryEngine."""

        engine: HashMemoryEngine
        top_k: Optional[int] = None
        mode: Optional[str] = None

        class Config:
            arbitrary_types_allowed = True

        def _get_relevant_documents(
            self,
            query: str,
            *,
            run_manager: "CallbackManagerForRetrieverRun" = None,
        ) -> List["Document"]:
            results = self.engine.search(query, top_k=self.top_k, mode=self.mode)
            return [
                Document(
                    page_content=r.text,
                    metadata={
                        "chunk_id": r.chunk_id,
                        "source": r.source,
                        "title": r.title,
                        "position": r.position,
                        "score": r.score,
                        "document_id": r.document_id,
                    },
                )
                for r in results
            ]

    return HashMemoryRetriever(engine=engine, top_k=top_k, mode=mode)
