"""Hybrid search in Qdrant: dense + sparse prefetch -> RRF fusion."""

import re
import logging
from dataclasses import dataclass

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Filter, FieldCondition, MatchText,
    Prefetch, FusionQuery, Fusion, SparseVector,
)

logger = logging.getLogger(__name__)

# Tokenisation pattern - MUST stay identical to indexer/indexer.py!
_TOKEN_RE = re.compile(r"[а-яёa-z]{2,}", re.IGNORECASE)


def _text_to_sparse(text: str, vocab_size: int) -> SparseVector:
    """TF sparse vector for a query. Qdrant applies IDF at search time."""
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        return SparseVector(indices=[], values=[])
    total = len(tokens)
    counts: dict[int, float] = {}
    for token in tokens:
        tid = abs(hash(token)) % vocab_size
        counts[tid] = counts.get(tid, 0.0) + 1.0
    return SparseVector(
        indices=list(counts.keys()),
        values=[v / total for v in counts.values()],
    )


@dataclass
class RetrievedChunk:
    chunk_id: str
    document_id: str
    title: str
    namespace: str
    wiki_url: str
    section_heading: str
    heading_hierarchy: list[str]
    content: str
    chunk_type: str
    chunk_sequence: int
    rrf_score: float    # RRF score, not cosine similarity
    rerank_score: float = 0.0


class RetrieverService:

    def __init__(
        self,
        qdrant_host: str,
        qdrant_port: int,
        collection_name: str,
        prefetch_limit: int = 50,
        timeout: float = 30.0,
        sparse_vocab_size: int = 30_000,
    ) -> None:
        self._client = AsyncQdrantClient(host=qdrant_host, port=qdrant_port, timeout=timeout)
        self._collection = collection_name
        self._prefetch_limit = prefetch_limit
        self._sparse_vocab_size = sparse_vocab_size

    async def retrieve(
        self,
        dense_vector: list[float],
        query_text: str,
        top_k: int = 50,
        namespace_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        sparse_vec = _text_to_sparse(query_text, self._sparse_vocab_size)

        qdrant_filter = None
        if namespace_filter:
            qdrant_filter = Filter(
                must=[
                    FieldCondition(
                        key="namespace",
                        match=MatchText(text=namespace_filter),
                    )
                ]
            )

        try:
            result = await self._client.query_points(
                collection_name=self._collection,
                prefetch=[
                    Prefetch(
                        query=dense_vector,
                        using="dense",
                        limit=self._prefetch_limit,
                        filter=qdrant_filter,
                    ),
                    Prefetch(
                        query=sparse_vec,
                        using="sparse",
                        limit=self._prefetch_limit,
                        filter=qdrant_filter,
                    ),
                ],
                query=FusionQuery(fusion=Fusion.RRF),
                limit=top_k,
                with_payload=True,
            )
        except Exception as exc:
            logger.error("Qdrant query error: %s", exc)
            raise RuntimeError(f"Qdrant unavailable: {exc}") from exc

        chunks = []
        for pt in result.points:
            p = pt.payload or {}
            chunks.append(RetrievedChunk(
                chunk_id=str(pt.id),
                document_id=p.get("document_id", ""),
                title=p.get("title", ""),
                namespace=p.get("namespace", ""),
                wiki_url=p.get("wiki_url", ""),
                section_heading=p.get("section_heading", ""),
                heading_hierarchy=p.get("heading_hierarchy", []),
                content=p.get("content", ""),
                chunk_type=p.get("chunk_type", "text"),
                chunk_sequence=p.get("chunk_sequence", 0),
                rrf_score=round(pt.score, 6),
            ))

        logger.debug("Retrieved %d chunks for query", len(chunks))
        return chunks

    async def dense_top1_score(
        self,
        dense_vector: list[float],
        namespace_filter: str | None = None,
    ) -> float:
        """Cosine similarity of the best dense match, used for no-answer detection."""
        qdrant_filter = None
        if namespace_filter:
            qdrant_filter = Filter(
                must=[FieldCondition(key="namespace", match=MatchText(text=namespace_filter))]
            )
        try:
            result = await self._client.query_points(
                collection_name=self._collection,
                query=dense_vector,
                using="dense",
                limit=1,
                with_payload=False,
                query_filter=qdrant_filter,
            )
            if result.points:
                return result.points[0].score
            return 0.0
        except Exception as exc:
            logger.warning("dense_top1_score error: %s", exc)
            return 0.0

    async def get_namespaces(self) -> list[str]:
        """Scrolls the whole collection and collects the distinct namespaces."""
        namespaces: set[str] = set()
        offset = None
        while True:
            records, next_offset = await self._client.scroll(
                collection_name=self._collection,
                limit=500,
                offset=offset,
                with_payload=["namespace"],
                with_vectors=False,
            )
            for pt in records:
                ns = (pt.payload or {}).get("namespace", "")
                if ns:
                    namespaces.add(ns)
            if next_offset is None:
                break
            offset = next_offset
        return sorted(namespaces)

    async def get_count(self) -> int:
        result = await self._client.count(collection_name=self._collection)
        return result.count

    async def close(self) -> None:
        await self._client.close()
