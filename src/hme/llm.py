"""Answer generation back-ends.

Two implementations share the same tiny interface — ``generate(system, context,
question) -> str``:

* :class:`EchoLLM` is the offline default.  It performs *no* network I/O: it
  scores sentences in the retrieved context against the question by simple word
  overlap and returns the best-matching sentence(s) plus a ``Sources:`` list.
  This keeps the whole engine usable (and testable) with zero external services.
* :class:`OpenAICompatibleLLM` targets any OpenAI-compatible chat endpoint.  The
  ``openai`` package is imported lazily so it is never a hard dependency; a clear
  error is raised only if someone actually tries to use it without it installed.

Per the plan, an LLM only ever receives the *original* retrieved text — never
hashes or internal identifiers.
"""
from __future__ import annotations

import re
from typing import List


# Split context into sentences while tolerating the "Sources:" style newlines
# and bullet markers that show up in retrieved chunks.
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD_RE = re.compile(r"[A-Za-z0-9]+")


def _tokens(text: str) -> set:
    return {w.lower() for w in _WORD_RE.findall(text)}


def _split_sentences(text: str) -> List[str]:
    parts = [s.strip() for s in _SENTENCE_RE.split(text)]
    return [s for s in parts if s]


def _split_context(context: str):
    """Yield ``(source_label, block_body)`` pairs from a formatted context.

    The context is expected to be a sequence of blocks, each optionally prefixed
    with a ``[source]`` / ``Source: ...`` header.  We are forgiving: anything we
    cannot parse is treated as a single unlabelled block.
    """
    blocks = re.split(r"\n\s*\n", context.strip()) if context else []
    out = []
    for block in blocks:
        block = block.strip()
        if not block:
            continue
        label = None
        m = re.match(r"^\[(?P<label>[^\]]+)\]\s*(?P<body>.*)$", block, re.DOTALL)
        if m:
            label = m.group("label").strip()
            body = m.group("body").strip()
        else:
            m2 = re.match(
                r"^(?:source|title)\s*:\s*(?P<label>.+?)\n(?P<body>.*)$",
                block,
                re.IGNORECASE | re.DOTALL,
            )
            if m2:
                label = m2.group("label").strip()
                body = m2.group("body").strip()
            else:
                body = block
        out.append((label, body))
    return out


class EchoLLM:
    """Offline, extractive 'LLM': quotes the most question-relevant sentences."""

    name = "echo"

    def __init__(self, max_sentences: int = 2) -> None:
        self.max_sentences = int(max_sentences)

    def generate(self, system: str, context: str, question: str) -> str:
        q_tokens = _tokens(question)
        blocks = _split_context(context)

        # Score every sentence by word overlap with the question, keeping track
        # of which source block it came from.
        scored = []
        for label, body in blocks:
            for sentence in _split_sentences(body):
                s_tokens = _tokens(sentence)
                if not s_tokens:
                    continue
                overlap = len(q_tokens & s_tokens)
                # Length-normalised so a long sentence does not win by sheer size.
                score = overlap / (1.0 + len(s_tokens) ** 0.5)
                scored.append((score, overlap, sentence, label))

        # Fall back gracefully when there is no usable context.
        if not scored:
            return (
                "I could not find anything in the provided context to answer: "
                f"{question.strip()}"
            )

        scored.sort(key=lambda t: (t[0], t[1]), reverse=True)

        chosen = []
        seen = set()
        sources = []
        for score, overlap, sentence, label in scored:
            if overlap == 0:
                break
            if sentence in seen:
                continue
            seen.add(sentence)
            chosen.append(sentence)
            if label and label not in sources:
                sources.append(label)
            if len(chosen) >= self.max_sentences:
                break

        if not chosen:
            # Nothing overlapped the question; quote the single top sentence so
            # the answer is still grounded rather than empty.
            top = scored[0]
            chosen = [top[2]]
            if top[3]:
                sources = [top[3]]

        answer = " ".join(chosen)
        lines = [answer]
        if sources:
            lines.append("")
            lines.append("Sources:")
            for src in sources:
                lines.append(f"- {src}")
        return "\n".join(lines)


class OpenAICompatibleLLM:
    """Chat completion via any OpenAI-compatible endpoint (lazy ``openai``)."""

    name = "openai-compatible"

    def __init__(self, model: str, base_url: str = None, api_key: str = None) -> None:
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self._client = None

    def _get_client(self):
        if self._client is not None:
            return self._client
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - depends on env
            raise RuntimeError(
                "OpenAICompatibleLLM requires the 'openai' package. "
                "Install it with `pip install openai`, or use EchoLLM for the "
                "fully offline default."
            ) from exc
        kwargs = {}
        if self.base_url is not None:
            kwargs["base_url"] = self.base_url
        if self.api_key is not None:
            kwargs["api_key"] = self.api_key
        self._client = OpenAI(**kwargs)
        return self._client

    def generate(self, system: str, context: str, question: str) -> str:
        client = self._get_client()
        user = (
            f"Context:\n{context}\n\n"
            f"Question: {question}\n\n"
            "Answer using only the context above and cite your sources."
        )
        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        return response.choices[0].message.content
