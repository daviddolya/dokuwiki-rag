"""Application settings, read from .env through pydantic-settings."""

from pathlib import Path

from pydantic import Field, computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict

# .env sits at the project root, one level above api/
_ENV_FILE = Path(__file__).parent.parent / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(_ENV_FILE),
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    # Ollama
    ollama_base_url: str = Field(default="http://ollama:11434")
    llm_model: str = Field(default="qwen3:8b")
    embed_model: str = Field(default="bge-m3")
    reranker_model: str = Field(default="BAAI/bge-reranker-v2-m3")
    # "none" | "llm" | "cross-encoder"
    reranker_type: str = Field(default="none")

    # Qdrant
    qdrant_host: str = Field(default="qdrant")
    qdrant_port: int = Field(default=6333)
    qdrant_grpc_port: int = Field(default=6334)
    qdrant_collection: str = Field(default="wiki_chunks")

    # Sparse vector (must match between indexer and api!)
    sparse_vocab_size: int = Field(default=30_000)

    # API
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)
    log_level: str = Field(default="INFO")

    # Timeouts (seconds)
    ollama_timeout: float = Field(default=120.0)
    ollama_generate_timeout: float = Field(default=180.0)
    qdrant_timeout: float = Field(default=30.0)

    # RAG — chunking
    chunk_size: int = Field(default=512)
    chunk_overlap_pct: float = Field(default=0.15)
    retrieval_top_k: int = Field(default=50)
    rerank_top_n: int = Field(default=5)
    dense_weight: float = Field(default=0.5)
    sparse_weight: float = Field(default=0.5)
    # 0.0 disables it. Checked against dense cosine similarity from Qdrant. Recommended: 0.35
    similarity_threshold: float = Field(default=0.0)

    # Content truncation (characters)
    generator_max_chunk_chars: int = Field(default=600)
    reranker_max_chunk_chars: int = Field(default=512)
    content_preview_length: int = Field(default=200)

    # LLM generation
    llm_temperature: float = Field(default=0.1)
    llm_max_tokens: int = Field(default=1024)
    llm_num_ctx: int = Field(default=8192)
    llm_disable_thinking: bool = Field(default=True)

    # Contextualizer (indexer)
    context_model: str = Field(default="qwen3:8b")
    context_temperature: float = Field(default=0.1)
    context_max_tokens: int = Field(default=100)
    context_chunk_chars: int = Field(default=500)

    # No-answer message
    no_answer_message: str = Field(
        default="The documentation does not contain information on this question."
    )

    # Wiki
    wiki_base_url: str = Field(default="http://wiki.example.com")
    wiki_data_path: str = Field(default="/wiki-data/pages")

    # Frontend
    api_base_url: str = Field(default="http://localhost:8000")
    cors_origins: str = Field(default="http://localhost:8501,http://localhost:3000,http://frontend:8501")
    max_history_turns: int = Field(default=10)

    @computed_field
    @property
    def chunk_overlap(self) -> int:
        """Derived from chunk_size * chunk_overlap_pct."""
        return int(self.chunk_size * self.chunk_overlap_pct)

    @property
    def qdrant_url(self) -> str:
        return f"http://{self.qdrant_host}:{self.qdrant_port}"

    @property
    def ollama_embed_url(self) -> str:
        return f"{self.ollama_base_url}/api/embed"

    @property
    def ollama_chat_url(self) -> str:
        return f"{self.ollama_base_url}/api/chat"


settings = Settings()
