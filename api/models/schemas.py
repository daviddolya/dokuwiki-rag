"""Pydantic models for the API."""

from typing import Literal
from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    history: list[ChatMessage] = Field(default_factory=list)
    namespace_filter: str | None = None


class SourceChunk(BaseModel):
    """A single source cited in an answer."""
    rank: int
    title: str
    section: str
    namespace: str
    wiki_url: str
    score: float
    content_preview: str  # first 200 characters


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]
    latency: dict[str, float]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    qdrant: bool
    ollama: bool
    reranker: bool
    doc_count: int = 0


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=10, ge=1, le=50)
    namespace_filter: str | None = None


class SearchResultChunk(BaseModel):
    title: str
    section: str
    namespace: str
    wiki_url: str
    rrf_score: float
    content: str


class SearchResponse(BaseModel):
    results: list[SearchResultChunk]
    latency: dict[str, float]


class NamespacesResponse(BaseModel):
    namespaces: list[str]
    total: int


# ── Indexing ──────────────────────────────────────────────

class IndexingStartRequest(BaseModel):
    use_context: bool = Field(default=True, description="Use LLM contextualisation for chunks")
    doc_limit: int = Field(default=0, ge=0, description="Document limit (0 = all)")
    chunk_size: int = Field(default=512, ge=64, le=2048)
    chunk_overlap_pct: float = Field(default=0.15, ge=0.0, le=0.5)
    embed_batch_size: int = Field(default=16, ge=1, le=128)
    context_model: str = Field(default="qwen3:8b")


class IndexingLogEntry(BaseModel):
    ts: float
    message: str


class IndexingStatusResponse(BaseModel):
    running: bool
    stage: str = ""
    progress: float = 0.0
    docs_total: int = 0
    chunks_total: int = 0
    chunks_indexed: int = 0
    elapsed: float = 0.0
    logs: list[IndexingLogEntry] = Field(default_factory=list)
    error: str | None = None
