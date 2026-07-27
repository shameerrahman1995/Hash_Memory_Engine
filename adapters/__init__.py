"""Optional framework adapters for the Hash Memory Engine.

Each adapter wraps a :class:`hme.pipeline.HashMemoryEngine` for use with a
third-party ecosystem. Every third-party dependency (``openai``, ``langchain``,
``llama-index``) is imported **lazily** so that this package — and each module in
it — imports cleanly even when none of those packages are installed. A clear,
actionable error is raised only when an adapter is actually used without its
optional dependency present.

Submodules
----------
* :mod:`adapters.openai_compatible` — answer via any OpenAI-compatible chat
  endpoint using :class:`hme.llm.OpenAICompatibleLLM`.
* :mod:`adapters.langchain_adapter` — a LangChain ``BaseRetriever`` shim.
* :mod:`adapters.llamaindex_adapter` — a LlamaIndex retriever shim.

The submodules are intentionally *not* imported here, so that importing
``adapters`` never triggers an optional dependency import.
"""

__all__ = [
    "openai_compatible",
    "langchain_adapter",
    "llamaindex_adapter",
]
