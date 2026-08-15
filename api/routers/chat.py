"""Router for /api/*"""

import logging
import time

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse

from models.schemas import (
    ChatRequest, ChatResponse, HealthResponse,
    SearchRequest, SearchResponse, SearchResultChunk,
    NamespacesResponse,
)
from services.pipeline import RAGPipeline

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api")


def get_pipeline(request: Request) -> RAGPipeline:
    return request.app.state.pipeline


@router.post("/chat", response_model=ChatResponse)
async def chat(
    body: ChatRequest,
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> ChatResponse:
    try:
        return await pipeline.run(body)
    except RuntimeError as exc:
        logger.error("Pipeline error: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        logger.exception("Unexpected pipeline error")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.post("/chat/stream")
async def chat_stream(
    body: ChatRequest,
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> StreamingResponse:
    """SSE streaming. Events: sources -> token x N -> done (or error)."""
    return StreamingResponse(
        pipeline.run_stream(body),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # disable nginx buffering
        },
    )


@router.post("/search", response_model=SearchResponse)
async def search(
    body: SearchRequest,
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> SearchResponse:
    """Debug endpoint: embed + retrieve, no LLM generation."""
    latency: dict[str, float] = {}

    try:
        t0 = time.perf_counter()
        dense_vec = await pipeline._embedder.embed(body.query)
        latency["embed"] = round(time.perf_counter() - t0, 3)

        t0 = time.perf_counter()
        chunks = await pipeline._retriever.retrieve(
            dense_vector=dense_vec,
            query_text=body.query,
            top_k=body.top_k,
            namespace_filter=body.namespace_filter,
        )
        latency["retrieve"] = round(time.perf_counter() - t0, 3)

    except RuntimeError as exc:
        logger.error("Search error: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception:
        logger.exception("Unexpected search error")
        raise HTTPException(status_code=500, detail="Internal server error")

    results = [
        SearchResultChunk(
            title=c.title,
            section=c.section_heading or c.title,
            namespace=c.namespace,
            wiki_url=c.wiki_url,
            rrf_score=c.rrf_score,
            content=c.content,
        )
        for c in chunks
    ]
    logger.info("Search: query=%r top_k=%d found=%d", body.query[:60], body.top_k, len(results))
    return SearchResponse(results=results, latency=latency)


@router.get("/namespaces", response_model=NamespacesResponse)
async def namespaces(
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> NamespacesResponse:
    try:
        ns_list = await pipeline.get_namespaces()
    except Exception as exc:
        logger.error("get_namespaces error: %s", exc)
        raise HTTPException(status_code=503, detail=f"Qdrant unavailable: {exc}")
    return NamespacesResponse(namespaces=ns_list, total=len(ns_list))


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    from config import settings

    pipeline: RAGPipeline = request.app.state.pipeline

    qdrant_ok = False
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            resp = await client.get(f"{settings.qdrant_url}/")
            qdrant_ok = resp.status_code == 200
    except Exception:
        pass

    ollama_ok = False
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            resp = await client.get(f"{settings.ollama_base_url}/api/tags")
            ollama_ok = resp.status_code == 200
    except Exception:
        pass

    # NoneReranker and LLMReranker need no loading - always ready
    reranker_ok = pipeline._reranker is not None

    doc_count = 0
    if qdrant_ok:
        try:
            doc_count = await pipeline._retriever.get_count()
        except Exception:
            pass

    status = "ok" if (qdrant_ok and ollama_ok and reranker_ok) else "degraded"
    return HealthResponse(
        status=status,
        qdrant=qdrant_ok,
        ollama=ollama_ok,
        reranker=reranker_ok,
        doc_count=doc_count,
    )
