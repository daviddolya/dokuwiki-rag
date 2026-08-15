"""
Answer generation with citations, through Ollama.

Sources are numbered [1]..[N] in the prompt, the LLM cites them by number,
and post-processing rewrites [N] into [[N]](wiki_url).
"""

import json
import logging
import re
from typing import AsyncGenerator

import httpx

from services.retriever import RetrievedChunk

logger = logging.getLogger(__name__)

def _build_prompt(
    question: str,
    chunks: list[RetrievedChunk],
    history: list[dict],
    system_prompt: str,
    source_template: str,
    max_chunk_chars: int = 600,
) -> list[dict]:
    messages: list[dict] = [{"role": "system", "content": system_prompt}]

    for msg in history:
        messages.append({"role": msg["role"], "content": msg["content"]})

    sources_text = "\n\n".join(
        source_template.format(
            n=i,
            namespace=c.namespace,
            section=c.section_heading or c.title,
            content=c.content[:max_chunk_chars],
        )
        for i, c in enumerate(chunks, 1)
    )

    user_content = (
        f"Sources:\n\n{sources_text}\n\n"
        f"Question: {question}\n\n"
        f"Answer (cite with [N], use the sources only):"
    )
    messages.append({"role": "user", "content": user_content})
    return messages


def _postprocess_citations(
    answer: str,
    chunks: list[RetrievedChunk],
) -> tuple[str, set[int]]:
    """Rewrites [N] -> [[N]](wiki_url). Returns the text and the set of indices actually used."""
    rank_map = {i: c.wiki_url for i, c in enumerate(chunks, 1)}
    used: set[int] = set()

    def replace_citation(m: re.Match) -> str:
        n = int(m.group(1))
        url = rank_map.get(n)
        if url:
            used.add(n)
            return f"[[{n}]]({url})"
        return m.group(0)

    result = re.sub(r"\[(\d+)\]", replace_citation, answer)
    return result, used


class GeneratorService:
    """
    Generator built on the native Ollama /api/chat.
    Chosen over /v1/chat/completions because only the native API supports options.num_ctx.
    """

    def __init__(
        self,
        ollama_base_url: str,
        model: str,
        system_prompt: str,
        source_template: str,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        num_ctx: int = 8192,
        timeout: float = 180.0,
        disable_thinking: bool = True,
        max_chunk_chars: int = 600,
    ) -> None:
        self._url = ollama_base_url.rstrip("/") + "/api/chat"
        self._model = model
        self._system_prompt = system_prompt
        self._source_template = source_template
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._num_ctx = num_ctx
        self._disable_thinking = disable_thinking
        self._max_chunk_chars = max_chunk_chars
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(timeout))

    async def generate(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        history: list[dict] | None = None,
    ) -> tuple[str, set[int]]:
        """Returns (answer_with_links, used_citation_indices)."""
        messages = _build_prompt(
            question, chunks, history or [],
            self._system_prompt, self._source_template, self._max_chunk_chars,
        )

        payload: dict = {
            "model": self._model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": self._temperature,
                "num_predict": self._max_tokens,
                "num_ctx": self._num_ctx,
            },
        }
        if self._disable_thinking:
            payload["think"] = False

        try:
            resp = await self._client.post(self._url, json=payload,
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            logger.error("Ollama generate error: %s", exc)
            raise RuntimeError(f"Ollama unavailable: {exc}") from exc

        data = resp.json()
        raw_answer = data.get("message", {}).get("content", "").strip()
        # Fallback: strip <think>...</think> if the model emitted it anyway
        if "<think>" in raw_answer:
            import re as _re
            raw_answer = _re.sub(r"<think>.*?</think>", "", raw_answer, flags=_re.DOTALL).strip()
        if not raw_answer:
            raise ValueError(f"Ollama returned an empty response: {data}")

        return _postprocess_citations(raw_answer, chunks)

    async def generate_stream(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        history: list[dict] | None = None,
    ) -> AsyncGenerator[str, None]:
        """Async token generator. Ollama emits one JSON object per line."""
        messages = _build_prompt(
            question, chunks, history or [],
            self._system_prompt, self._source_template, self._max_chunk_chars,
        )

        payload: dict = {
            "model": self._model,
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": self._temperature,
                "num_predict": self._max_tokens,
                "num_ctx": self._num_ctx,
            },
        }
        if self._disable_thinking:
            payload["think"] = False

        try:
            async with self._client.stream("POST", self._url, json=payload) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if chunk.get("done"):
                        break
                    token = chunk.get("message", {}).get("content", "")
                    if token:
                        yield token

        except httpx.HTTPError as exc:
            logger.error("Ollama stream error: %s", exc)
            raise RuntimeError(f"Ollama unavailable: {exc}") from exc

    async def close(self) -> None:
        await self._client.aclose()
