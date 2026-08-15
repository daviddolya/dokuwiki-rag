"""
Indexes chunks into Qdrant: dense (bge-m3, 1024d) + sparse (TF hash, IDF applied by Qdrant).

The sparse vector is a hand-rolled TF hash; Qdrant applies IDF automatically at query time.
The same logic lives in api/services/retriever.py - the two must stay identical.
"""

import re
import time
import logging
from typing import Any

import httpx
from tqdm import tqdm
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    Modifier,
    PointStruct,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from chunker import Chunk

logger = logging.getLogger(__name__)

# Tokenisation pattern - MUST stay identical to api/services/retriever.py!
_TOKEN_RE = re.compile(r"[а-яёa-z]{2,}", re.IGNORECASE)


class QdrantIndexer:

    def __init__(
        self,
        qdrant_host: str = "localhost",
        qdrant_port: int = 6333,
        ollama_base_url: str = "http://localhost:11434",
        collection_name: str = "wiki_chunks",
        embed_model: str = "bge-m3",
        embed_batch_size: int = 16,
        upsert_batch_size: int = 64,
        embed_timeout: float = 300.0,
        sparse_vocab_size: int = 30_000,
    ) -> None:
        self.client = QdrantClient(host=qdrant_host, port=qdrant_port, timeout=60)
        self.ollama_url = ollama_base_url.rstrip("/")
        self.collection_name = collection_name
        self.embed_model = embed_model
        self.embed_batch_size = embed_batch_size
        self.upsert_batch_size = upsert_batch_size
        self._sparse_vocab_size = sparse_vocab_size
        self._http = httpx.Client(timeout=httpx.Timeout(embed_timeout))

    def recreate_collection(self) -> None:
        """Drops the old collection and creates a new one: dense 1024d cosine + sparse IDF."""
        existing = {c.name for c in self.client.get_collections().collections}
        if self.collection_name in existing:
            logger.info("Dropping existing collection '%s'", self.collection_name)
            self.client.delete_collection(self.collection_name)

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config={
                "dense": VectorParams(size=1024, distance=Distance.COSINE),
            },
            sparse_vectors_config={
                "sparse": SparseVectorParams(modifier=Modifier.IDF),
            },
        )
        logger.info("Created collection '%s'", self.collection_name)

    def index_chunks(self, chunks: list[Chunk]) -> int:
        """Indexes chunks in batches. Returns how many were indexed successfully."""
        if not chunks:
            logger.warning("No chunks to index")
            return 0

        indexed = 0

        with tqdm(total=len(chunks), desc="Indexing", unit="chunk") as pbar:
            for batch_start in range(0, len(chunks), self.embed_batch_size):
                batch = chunks[batch_start : batch_start + self.embed_batch_size]
                # When a context_prefix exists, prepend it to the text before embedding
                texts = [
                    f"{c.context_prefix}\n\n{c.content}" if c.context_prefix else c.content
                    for c in batch
                ]

                try:
                    dense_vecs = self._embed_batch(texts)
                except Exception as exc:
                    logger.error(
                        "Embedding failed for batch %d-%d: %s",
                        batch_start, batch_start + len(batch), exc,
                    )
                    pbar.update(len(batch))
                    continue

                if len(dense_vecs) != len(batch):
                    logger.error(
                        "Ollama returned %d embeddings for %d texts, skipping the batch",
                        len(dense_vecs), len(batch),
                    )
                    pbar.update(len(batch))
                    continue

                points: list[PointStruct] = []
                for chunk, dense in zip(batch, dense_vecs):
                    sparse_indices, sparse_values = self._text_to_sparse(chunk.content)
                    points.append(
                        PointStruct(
                            id=chunk.chunk_id,
                            vector={
                                "dense": dense,
                                "sparse": SparseVector(
                                    indices=sparse_indices,
                                    values=sparse_values,
                                ),
                            },
                            payload=self._chunk_to_payload(chunk),
                        )
                    )

                # upsert in sub-batches in case embed_batch_size is large
                for upsert_start in range(0, len(points), self.upsert_batch_size):
                    upsert_batch = points[upsert_start : upsert_start + self.upsert_batch_size]
                    try:
                        self.client.upsert(
                            collection_name=self.collection_name,
                            points=upsert_batch,
                            wait=True,
                        )
                        indexed += len(upsert_batch)
                    except Exception as exc:
                        logger.error("Qdrant upsert failed: %s", exc)

                pbar.update(len(batch))

        logger.info("Indexed %d / %d chunks", indexed, len(chunks))
        return indexed

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        resp = self._http.post(
            f"{self.ollama_url}/api/embed",
            json={"model": self.embed_model, "input": texts},
        )
        resp.raise_for_status()
        data = resp.json()
        embeddings = data.get("embeddings", [])
        if not embeddings:
            raise ValueError(f"Ollama returned empty embeddings: {data}")
        return embeddings

    def _text_to_sparse(self, text: str) -> tuple[list[int], list[float]]:
        """
        TF sparse vector: token -> hash % vocab_size -> TF = count/total.
        Hash collisions simply add up, which is negligible at this vocabulary size.
        """
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            return [], []

        total = len(tokens)
        counts: dict[int, float] = {}
        for token in tokens:
            tid = abs(hash(token)) % self._sparse_vocab_size
            counts[tid] = counts.get(tid, 0.0) + 1.0

        indices = list(counts.keys())
        values = [v / total for v in counts.values()]
        return indices, values

    @staticmethod
    def _chunk_to_payload(chunk: Chunk) -> dict[str, Any]:
        return {
            "document_id": chunk.document_id,
            "title": chunk.title,
            "namespace": chunk.namespace,
            "wiki_url": chunk.wiki_url,
            "section_heading": chunk.section_heading,
            "heading_hierarchy": chunk.heading_hierarchy,
            "chunk_type": chunk.chunk_type,
            "chunk_sequence": chunk.chunk_sequence,
            # content lives in the payload, so retrieval needs no separate document store
            "content": chunk.content,
            "content_len": len(chunk.content),
            "context_prefix": chunk.context_prefix,
        }
