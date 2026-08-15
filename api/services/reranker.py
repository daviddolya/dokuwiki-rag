"""
Three reranker implementations behind one interface.

NoneReranker         - passthrough, takes top-K by rrf_score, 0 ms.
LLMReranker          - asks Qwen to score relevance from 0 to 10.
CrossEncoderReranker - sentence-transformers CrossEncoder.

Pick one with create_reranker(reranker_type, ...).
"""

import abc
import asyncio
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor

import httpx

from services.retriever import RetrievedChunk

logger = logging.getLogger(__name__)



class BaseReranker(abc.ABC):

    @abc.abstractmethod
    async def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Returns top_k chunks with rerank_score filled in, in descending order."""
        ...

    async def close(self) -> None:
        pass


class NoneReranker(BaseReranker):
    """Simply takes top-K without reordering."""

    async def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        result = chunks[:top_k]
        for c in result:
            c.rerank_score = c.rrf_score
        logger.debug("NoneReranker: %d/%d chunks", len(result), len(chunks))
        return result


class LLMReranker(BaseReranker):
    """
    Reordering via Qwen: one request for the whole batch, answered as comma-separated numbers.
    Falls back to rrf_score if Ollama is unavailable or the answer cannot be parsed.
    """

    def __init__(
        self,
        ollama_base_url: str,
        model: str,
        system_prompt: str,
        max_chunk_chars: int = 400,
        temperature: float = 0.0,
        timeout: float = 180.0,
    ) -> None:
        # /v1/chat/completions rather than /api/chat - the OpenAI format suits scoring better
        self._url = ollama_base_url.rstrip("/") + "/v1/chat/completions"
        self._model = model
        self._system_prompt = system_prompt
        self._max_chars = max_chunk_chars
        self._temperature = temperature
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(timeout))

    async def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        if not chunks:
            return []

        scores = await self._score_all(query, chunks)
        ranked = sorted(zip(scores, chunks), key=lambda x: x[0], reverse=True)

        result: list[RetrievedChunk] = []
        for score, chunk in ranked[:top_k]:
            chunk.rerank_score = score / 10.0
            result.append(chunk)

        logger.debug(
            "LLMReranker: %d->%d | raw scores=%s",
            len(chunks), len(result), [round(s, 1) for s in scores],
        )
        return result

    async def _score_all(
        self,
        query: str,
        chunks: list[RetrievedChunk],
    ) -> list[float]:
        docs_block = "\n\n".join(
            f"Document {i + 1}:\n{c.content[:self._max_chars]}"
            for i, c in enumerate(chunks)
        )
        user_content = (
            f"Query: {query}\n\n"
            f"{docs_block}\n\n"
            f"Rate each document 0-10 (comma-separated, {len(chunks)} numbers):"
        )

        try:
            resp = await self._client.post(
                self._url,
                json={
                    "model": self._model,
                    "messages": [
                        {"role": "system", "content": self._system_prompt},
                        {"role": "user",   "content": user_content},
                    ],
                    "temperature": self._temperature,
                    # 20 numbers is about 40 tokens; 128 leaves headroom
                    "max_tokens": 128,
                    "stream": False,
                    "think": False,
                },
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            logger.warning("LLMReranker: Ollama error (%s) - fallback", exc)
            return _fallback_scores(chunks)

        raw = resp.json()["choices"][0]["message"]["content"].strip()
        logger.debug("LLMReranker raw response: %r", raw[:120])
        return _parse_scores(raw, len(chunks))

    async def close(self) -> None:
        await self._client.aclose()


def _parse_scores(raw: str, n: int) -> list[float]:
    """
    Parses scores out of the LLM answer. Several strategies are tried because
    Qwen follows the format inconsistently - sometimes JSON, sometimes a markdown block.
    """
    clamp = lambda v: float(max(0, min(10, v)))
    clean = re.sub(r"```[a-z]*\n?", "", raw).strip()

    # Plain numbers separated by commas or spaces - the expected format
    nums = re.findall(r"\b\d+(?:\.\d+)?\b", clean)
    if len(nums) >= n:
        scores = [clamp(float(x)) for x in nums[:n]]
        if any(s > 0 for s in scores):
            return scores

    # A JSON array
    try:
        scores = json.loads(clean)
        if isinstance(scores, list) and len(scores) == n:
            return [clamp(s) for s in scores]
    except (json.JSONDecodeError, TypeError):
        pass

    # A JSON array somewhere inside the text
    m = re.search(r"\[[\d\s,\.]+\]", raw)
    if m:
        try:
            scores = json.loads(m.group())
            if isinstance(scores, list) and len(scores) == n:
                return [clamp(s) for s in scores]
        except (json.JSONDecodeError, TypeError):
            pass

    logger.warning("LLMReranker: could not parse scores from '%s'", raw[:120])
    return [5.0] * n


def _fallback_scores(chunks: list[RetrievedChunk]) -> list[float]:
    """Descending scores that preserve the original rrf ordering."""
    n = len(chunks)
    return [10.0 * (n - i) / n for i in range(n)]


_cross_encoder_executor = ThreadPoolExecutor(max_workers=1)


class CrossEncoderReranker(BaseReranker):
    """
    Reranker built on the sentence-transformers CrossEncoder (BAAI/bge-reranker-v2-m3).
    Scores land in [0, 1] after a sigmoid. On CPU: roughly 50-60 s for 50 chunks.
    predict() is synchronous, so it runs in an executor to keep the event loop free.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        max_chunk_chars: int = 512,
    ) -> None:
        from sentence_transformers import CrossEncoder as _CrossEncoder
        logger.info("CrossEncoderReranker: loading model %s ...", model_name)
        self._model = _CrossEncoder(model_name, max_length=max_chunk_chars)
        self._max_chars = max_chunk_chars
        logger.info("CrossEncoderReranker: model loaded")

    async def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        if not chunks:
            return []

        pairs = [(query, c.content[:self._max_chars]) for c in chunks]

        loop = asyncio.get_event_loop()
        scores: list[float] = await loop.run_in_executor(
            _cross_encoder_executor,
            lambda: self._model.predict(pairs, apply_softmax=False).tolist(),
        )

        # sigmoid maps the scores into [0, 1]
        import math
        def sigmoid(x: float) -> float:
            return 1.0 / (1.0 + math.exp(-x))

        for chunk, raw_score in zip(chunks, scores):
            chunk.rerank_score = round(sigmoid(raw_score), 6)

        sorted_chunks = sorted(chunks, key=lambda c: c.rerank_score, reverse=True)
        result = sorted_chunks[:top_k]
        logger.info(
            "CrossEncoderReranker: %d→%d | top score=%.4f",
            len(chunks), len(result), result[0].rerank_score if result else 0,
        )
        return result

    async def close(self) -> None:
        pass


def create_reranker(
    reranker_type: str,
    ollama_base_url: str = "http://ollama:11434",
    model: str = "qwen3:8b",
    timeout: float = 180.0,
    max_chunk_chars: int = 512,
    system_prompt: str = "",
) -> BaseReranker:
    t = reranker_type.lower().strip()
    if t == "none":
        logger.info("Reranker: NoneReranker (passthrough)")
        return NoneReranker()
    elif t == "llm":
        logger.info("Reranker: LLMReranker (model=%s)", model)
        return LLMReranker(
            ollama_base_url=ollama_base_url,
            model=model,
            system_prompt=system_prompt,
            max_chunk_chars=max_chunk_chars,
            timeout=timeout,
        )
    elif t == "cross-encoder":
        logger.info("Reranker: CrossEncoderReranker (model=%s)", model)
        return CrossEncoderReranker(model_name=model, max_chunk_chars=max_chunk_chars)
    else:
        logger.warning("Unknown RERANKER_TYPE=%r - falling back to NoneReranker", reranker_type)
        return NoneReranker()
