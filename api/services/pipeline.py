"""Orchestrates the RAG pipeline: embed -> retrieve -> rerank -> generate."""

import json
import logging
import time
from typing import AsyncGenerator

from models.schemas import ChatRequest, ChatResponse, SourceChunk
from services.embedder import EmbedderService
from services.retriever import RetrieverService, RetrievedChunk
from services.reranker import BaseReranker
from services.generator import GeneratorService, _postprocess_citations

logger = logging.getLogger(__name__)


def _to_source_chunk(c: RetrievedChunk, rank: int, preview_length: int = 200) -> SourceChunk:
    return SourceChunk(
        rank=rank,
        title=c.title,
        section=c.section_heading or c.title,
        namespace=c.namespace,
        wiki_url=c.wiki_url,
        score=round(c.rerank_score, 4),
        content_preview=c.content[:preview_length],
    )


class RAGPipeline:

    def __init__(
        self,
        embedder: EmbedderService,
        retriever: RetrieverService,
        reranker: BaseReranker,
        generator: GeneratorService,
        retrieval_top_k: int = 50,
        rerank_top_n: int = 5,
        similarity_threshold: float = 0.0,
        ns_cache_ttl: int = 300,
        content_preview_length: int = 200,
        no_answer_message: str = "The documentation does not contain information on this question.",
    ) -> None:
        self._embedder = embedder
        self._retriever = retriever
        self._reranker = reranker
        self._generator = generator
        self._retrieval_top_k = retrieval_top_k
        self._rerank_top_n = rerank_top_n
        self._similarity_threshold = similarity_threshold
        self._ns_cache_ttl = ns_cache_ttl
        self._content_preview_length = content_preview_length
        self._no_answer_message = no_answer_message
        self._ns_cache: list[str] = []
        self._ns_cache_time: float = 0.0

    async def get_namespaces(self) -> list[str]:
        """Returns the namespace list from a TTL cache, 5 minutes by default."""
        now = time.time()
        if self._ns_cache and now - self._ns_cache_time < self._ns_cache_ttl:
            return self._ns_cache
        self._ns_cache = await self._retriever.get_namespaces()
        self._ns_cache_time = now
        return self._ns_cache

    async def run(self, request: ChatRequest) -> ChatResponse:
        latency: dict[str, float] = {}

        t0 = time.perf_counter()
        dense_vec = await self._embedder.embed(request.question)
        latency["embed"] = round(time.perf_counter() - t0, 3)

        t0 = time.perf_counter()
        candidates: list[RetrievedChunk] = await self._retriever.retrieve(
            dense_vector=dense_vec,
            query_text=request.question,
            top_k=self._retrieval_top_k,
            namespace_filter=request.namespace_filter,
        )
        latency["retrieve"] = round(time.perf_counter() - t0, 3)

        if not candidates:
            logger.warning("Qdrant returned 0 candidates for query: %s", request.question[:80])
            return ChatResponse(
                answer=self._no_answer_message,
                sources=[],
                latency=latency,
            )

        if self._similarity_threshold > 0:
            t0 = time.perf_counter()
            best_cosine = await self._retriever.dense_top1_score(
                dense_vector=dense_vec,
                namespace_filter=request.namespace_filter,
            )
            latency["best_cosine"] = round(time.perf_counter() - t0, 3)
            if best_cosine < self._similarity_threshold:
                logger.info(
                    "Similarity threshold not met | cosine=%.4f threshold=%.4f question=%s",
                    best_cosine, self._similarity_threshold, request.question[:80],
                )
                return ChatResponse(
                    answer=self._no_answer_message,
                    sources=[],
                    latency=latency,
                )

        t0 = time.perf_counter()
        ranked: list[RetrievedChunk] = await self._reranker.rerank(
            query=request.question,
            chunks=candidates,
            top_k=self._rerank_top_n,
        )
        latency["rerank"] = round(time.perf_counter() - t0, 3)

        history = [{"role": m.role, "content": m.content} for m in request.history]

        t0 = time.perf_counter()
        answer, used_indices = await self._generator.generate(
            question=request.question,
            chunks=ranked,
            history=history,
        )
        latency["generate"] = round(time.perf_counter() - t0, 3)

        # Only the sources actually cited make it into the response
        sources = [
            _to_source_chunk(c, i + 1, self._content_preview_length)
            for i, c in enumerate(ranked)
            if (i + 1) in used_indices
        ]

        logger.info(
            "RAG pipeline OK | embed=%.2fs retrieve=%.2fs cosine=%.3fs rerank=%.2fs generate=%.2fs | "
            "candidates=%d reranked=%d cited=%d",
            latency.get("embed", 0), latency.get("retrieve", 0),
            latency.get("best_cosine", 0), latency.get("rerank", 0), latency.get("generate", 0),
            len(candidates), len(ranked), len(sources),
        )

        return ChatResponse(answer=answer, sources=sources, latency=latency)

    async def run_stream(
        self, request: ChatRequest
    ) -> AsyncGenerator[str, None]:
        """
        SSE events:
          {"type": "sources", "data": [...]}
          {"type": "token",   "data": "text"}
          {"type": "done",    "answer": "...", "sources": [...]}
          {"type": "error",   "data": "..."}
        """

        def sse(event: dict) -> str:
            return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

        try:
            dense_vec = await self._embedder.embed(request.question)
            candidates = await self._retriever.retrieve(
                dense_vector=dense_vec,
                query_text=request.question,
                top_k=self._retrieval_top_k,
                namespace_filter=request.namespace_filter,
            )

            if not candidates:
                yield sse({"type": "token", "data": self._no_answer_message})
                yield sse({"type": "done", "sources": []})
                return

            if self._similarity_threshold > 0:
                best_cosine = await self._retriever.dense_top1_score(
                    dense_vector=dense_vec,
                    namespace_filter=request.namespace_filter,
                )
                if best_cosine < self._similarity_threshold:
                    logger.info(
                        "Similarity threshold not met | cosine=%.4f threshold=%.4f question=%s",
                        best_cosine, self._similarity_threshold, request.question[:80],
                    )
                    yield sse({"type": "token", "data": self._no_answer_message})
                    yield sse({"type": "done", "sources": []})
                    return

            ranked: list[RetrievedChunk] = await self._reranker.rerank(
                query=request.question,
                chunks=candidates,
                top_k=self._rerank_top_n,
            )
        except Exception as exc:
            logger.error("Pipeline stream error (pre-generate): %s", exc)
            yield sse({"type": "error", "data": str(exc)})
            return

        # Send sources immediately - the UI shows the cards while the LLM is still working
        sources_payload = [
            {
                "rank": i + 1,
                "title": c.title,
                "section": c.section_heading or c.title,
                "wiki_url": c.wiki_url,
                "namespace": c.namespace,
                "score": round(c.rerank_score, 4),
                "content_preview": c.content[:self._content_preview_length],
            }
            for i, c in enumerate(ranked)
        ]
        yield sse({"type": "sources", "data": sources_payload})

        history = [{"role": m.role, "content": m.content} for m in request.history]
        full_tokens: list[str] = []

        try:
            async for token in self._generator.generate_stream(
                question=request.question,
                chunks=ranked,
                history=history,
            ):
                full_tokens.append(token)
                yield sse({"type": "token", "data": token})
        except Exception as exc:
            logger.error("Pipeline stream error (generate): %s", exc)
            yield sse({"type": "error", "data": str(exc)})
            return

        raw_answer = "".join(full_tokens)
        final_answer, used_indices = _postprocess_citations(raw_answer, ranked)

        # Keep only the sources actually referenced in the answer
        cited_sources = [s for s in sources_payload if s["rank"] in used_indices]
        yield sse({"type": "done", "answer": final_answer, "sources": cited_sources})
