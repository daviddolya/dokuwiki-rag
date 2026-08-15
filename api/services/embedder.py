"""Dense embeddings through Ollama /api/embed (bge-m3, 1024d)."""

import logging
import httpx

logger = logging.getLogger(__name__)


class EmbedderService:

    def __init__(self, ollama_base_url: str, model: str, timeout: float = 120.0) -> None:
        self._url = ollama_base_url.rstrip("/") + "/api/embed"
        self._model = model
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(timeout))

    async def embed(self, text: str) -> list[float]:
        """Returns a 1024d vector for a single text."""
        return (await self.embed_batch([text]))[0]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        try:
            resp = await self._client.post(
                self._url,
                json={"model": self._model, "input": texts},
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            logger.error("Ollama embed error: %s", exc)
            raise RuntimeError(f"Ollama unavailable: {exc}") from exc

        data = resp.json()
        embeddings = data.get("embeddings", [])
        if len(embeddings) != len(texts):
            raise ValueError(
                f"Ollama returned {len(embeddings)} embeddings for {len(texts)} texts"
            )
        return embeddings

    async def close(self) -> None:
        await self._client.aclose()
