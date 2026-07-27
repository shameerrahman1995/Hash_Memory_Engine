"""OpenAI-compatible RAG adapter (optional).

Wraps a :class:`hme.pipeline.HashMemoryEngine` so that retrieved context is sent
to any OpenAI-compatible chat-completions endpoint (OpenAI itself, a local
vLLM / Ollama / LM Studio server, Together, Groq, ...). Retrieval, dedup and
compression are handled entirely by the engine; only the final answer-generation
step calls the hosted model.

Optional dependency
-------------------
The ``openai`` package is imported **lazily**, inside
:class:`hme.llm.OpenAICompatibleLLM`, only when :meth:`OpenAICompatibleRAG.answer`
is called. This module therefore imports cleanly without ``openai`` installed;
a clear error is raised only if you try to generate an answer without it::

    pip install openai            # or:  pip install "hash-memory-engine[openai]"

Usage
-----
::

    from hme import HashMemoryEngine, Config
    from adapters.openai_compatible import OpenAICompatibleRAG

    engine = HashMemoryEngine(Config(embedding_backend="hashing"))
    engine.ingest_text("BLAKE3 is a fast cryptographic hash.", source="doc1")

    rag = OpenAICompatibleRAG(
        engine,
        model="gpt-4o-mini",
        # base_url="http://localhost:11434/v1",  # e.g. a local server
        # api_key="sk-...",                       # or set OPENAI_API_KEY
    )
    result = rag.answer("What is BLAKE3?", top_k=5)
    print(result.answer)
    print(result.sources)
"""
from __future__ import annotations

from typing import List, Optional

from hme.llm import OpenAICompatibleLLM
from hme.pipeline import HashMemoryEngine
from hme.types import AnswerResult, RetrievalResult


class OpenAICompatibleRAG:
    """RAG over a :class:`HashMemoryEngine`, answering via a hosted chat model.

    Parameters
    ----------
    engine:
        An already-constructed (and typically already-ingested)
        :class:`HashMemoryEngine`.
    model:
        The model name to request from the endpoint (e.g. ``"gpt-4o-mini"``).
    base_url:
        Optional override for the API base URL. Point this at any
        OpenAI-compatible server; leave ``None`` for the default OpenAI URL.
    api_key:
        Optional API key. If ``None`` the underlying client falls back to the
        ``OPENAI_API_KEY`` environment variable.
    """

    def __init__(
        self,
        engine: HashMemoryEngine,
        model: str,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> None:
        self.engine = engine
        # Lazily wraps ``openai``; construction here does NOT import it.
        self.llm = OpenAICompatibleLLM(
            model=model, base_url=base_url, api_key=api_key
        )

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        mode: Optional[str] = None,
    ) -> List[RetrievalResult]:
        """Retrieve ranked chunks for ``query`` (no LLM call)."""
        return self.engine.search(query, top_k=top_k, mode=mode)

    def answer(
        self,
        query: str,
        top_k: Optional[int] = None,
        mode: Optional[str] = None,
    ) -> AnswerResult:
        """Retrieve context and generate an answer via the hosted model.

        This is a thin pass-through to :meth:`HashMemoryEngine.answer`, injecting
        the OpenAI-compatible LLM. The ``openai`` package is required *only* at
        this point; a :class:`RuntimeError` with install instructions is raised
        if it is missing.
        """
        return self.engine.answer(query, top_k=top_k, mode=mode, llm=self.llm)
