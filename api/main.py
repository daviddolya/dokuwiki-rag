"""
FastAPI application for the RAG system.
Run: cd api && uvicorn main:app --reload --host 0.0.0.0 --port 8000
"""

import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import structlog
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from config import settings

# Docker: main.py in /app/, prompts in /app/prompts -> parent / "prompts"
# Local: main.py in api/, prompts in ../prompts -> parent.parent / "prompts"
_APP_DIR = Path(__file__).parent
_PROMPTS_DIR = _APP_DIR / "prompts" if (_APP_DIR / "prompts").is_dir() else _APP_DIR.parent / "prompts"


def _load_prompt(name: str) -> str:
    """Loads a prompt from disk. Fails fast if the file is missing."""
    path = _PROMPTS_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    return path.read_text(encoding="utf-8").strip()


from services.embedder import EmbedderService
from services.retriever import RetrieverService
from services.reranker import create_reranker
from services.generator import GeneratorService
from services.pipeline import RAGPipeline
from services.indexing import IndexingService
from routers.chat import router as chat_router
from routers.indexing import router as indexing_router


logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    stream=sys.stdout,
)
structlog.configure(
    wrapper_class=structlog.make_filtering_bound_logger(
        getattr(logging, settings.log_level.upper(), logging.INFO)
    ),
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting RAG API...")
    logger.info("Qdrant: %s:%d / %s", settings.qdrant_host, settings.qdrant_port, settings.qdrant_collection)
    logger.info("Ollama: %s | LLM: %s | Embed: %s", settings.ollama_base_url, settings.llm_model, settings.embed_model)
    logger.info("Reranker type: %s", settings.reranker_type)

    # Prompts - fail fast if any file is missing
    generator_system_prompt = _load_prompt("generator_system.txt")
    generator_source_template = _load_prompt("generator_source_template.txt")
    reranker_score_prompt = _load_prompt("reranker_score.txt")
    logger.info("Prompts loaded from %s", _PROMPTS_DIR)

    embedder = EmbedderService(
        ollama_base_url=settings.ollama_base_url,
        model=settings.embed_model,
        timeout=settings.ollama_timeout,
    )
    retriever = RetrieverService(
        qdrant_host=settings.qdrant_host,
        qdrant_port=settings.qdrant_port,
        collection_name=settings.qdrant_collection,
        prefetch_limit=settings.retrieval_top_k,
        timeout=settings.qdrant_timeout,
        sparse_vocab_size=settings.sparse_vocab_size,
    )
    reranker = create_reranker(
        reranker_type=settings.reranker_type,
        ollama_base_url=settings.ollama_base_url,
        model=settings.reranker_model,
        timeout=settings.ollama_generate_timeout,
        max_chunk_chars=settings.reranker_max_chunk_chars,
        system_prompt=reranker_score_prompt,
    )
    generator = GeneratorService(
        ollama_base_url=settings.ollama_base_url,
        model=settings.llm_model,
        system_prompt=generator_system_prompt,
        source_template=generator_source_template,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        num_ctx=settings.llm_num_ctx,
        timeout=settings.ollama_generate_timeout,
        disable_thinking=settings.llm_disable_thinking,
        max_chunk_chars=settings.generator_max_chunk_chars,
    )

    pipeline = RAGPipeline(
        embedder=embedder,
        retriever=retriever,
        reranker=reranker,
        generator=generator,
        retrieval_top_k=settings.retrieval_top_k,
        rerank_top_n=settings.rerank_top_n,
        similarity_threshold=settings.similarity_threshold,
        content_preview_length=settings.content_preview_length,
        no_answer_message=settings.no_answer_message,
    )

    app.state.pipeline = pipeline
    app.state.indexing_service = IndexingService()
    logger.info("RAG API ready to serve requests")
    yield

    logger.info("Shutting down RAG API...")
    await embedder.close()
    await retriever.close()
    await reranker.close()
    await generator.close()


app = FastAPI(
    title="DokuWiki RAG API",
    description="RAG over a corporate DokuWiki",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS - origin list from settings (CORS_ORIGINS in .env, comma-separated)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins.split(","),
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

app.include_router(chat_router)
app.include_router(indexing_router)


@app.get("/")
async def root():
    return {
        "name": "DokuWiki RAG API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/api/health",
    }
