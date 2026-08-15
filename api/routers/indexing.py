"""Router for /api/indexing/* - indexing control through the Docker container."""

import logging

from fastapi import APIRouter, Request

from models.schemas import IndexingStartRequest

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/indexing")


def _get_service(request: Request):
    return request.app.state.indexing_service


@router.post("/start")
async def start_indexing(body: IndexingStartRequest, request: Request):
    """Starts the indexer container with the given parameters."""
    svc = _get_service(request)
    result = svc.start(
        use_context=body.use_context,
        doc_limit=body.doc_limit,
        chunk_size=body.chunk_size,
        chunk_overlap_pct=body.chunk_overlap_pct,
        embed_batch_size=body.embed_batch_size,
        context_model=body.context_model,
    )
    return result


@router.get("/status")
async def indexing_status(request: Request):
    """Returns the indexer container status and its progress."""
    svc = _get_service(request)
    return svc.status()


@router.post("/stop")
async def stop_indexing(request: Request):
    """Stops the indexer container."""
    svc = _get_service(request)
    return svc.stop()


@router.post("/cleanup")
async def cleanup_indexing(request: Request):
    """Removes the stopped indexer container."""
    svc = _get_service(request)
    svc.cleanup()
    return {"ok": True}
