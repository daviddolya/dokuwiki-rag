"""Builds the eval dataset: random documents from Qdrant -> Q&A pairs via Qwen."""

import asyncio
import io
import json
import os
import random
import re
import sys
import uuid
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent.parent / ".env")

import httpx
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
COLLECTION = os.getenv("QDRANT_COLLECTION", "wiki_chunks")

N_DOCS = 20          # how many documents go into the dataset
N_QUESTIONS = 2      # questions per document
RANDOM_SEED = 42
MIN_CONTENT_LEN = 150   # minimum content length worth generating from
MAX_CONTENT_LEN = 2000  # how many characters to hand to Qwen

OUTPUT_FILE = Path(__file__).parent / "dataset.json"

_QA_PROMPT = """\
Read this fragment of corporate wiki documentation and produce exactly {n} question-answer pairs.

Rules:
- Questions must be specific and unambiguously answerable from the text
- Answers must be complete and grounded strictly in the text
- Language: the same language as the document (Russian for this corpus)
- Do not refer to "the text", "the document" or "the source" - questions must stand alone
- Format: a JSON array, for example [{{"question": "...", "answer": "..."}}]
- JSON only, no commentary

Document "{title}":
---
{content}
---

JSON array of {n} question-answer pairs:"""


async def _scroll_all(
    client: AsyncQdrantClient,
    payload_fields: list[str],
    scroll_filter: Filter | None = None,
) -> list:
    """Scroll-paginates through the whole collection."""
    records = []
    offset = None
    while True:
        batch, next_offset = await client.scroll(
            collection_name=COLLECTION,
            scroll_filter=scroll_filter,
            limit=500,
            offset=offset,
            with_payload=payload_fields,
            with_vectors=False,
        )
        records.extend(batch)
        if next_offset is None:
            break
        offset = next_offset
    return records


async def get_unique_documents(client: AsyncQdrantClient) -> dict[str, dict]:
    """Returns a dict of document_id -> {title, namespace, wiki_url}."""
    records = await _scroll_all(
        client, ["document_id", "title", "namespace", "wiki_url"]
    )
    docs: dict[str, dict] = {}
    for pt in records:
        p = pt.payload or {}
        doc_id = p.get("document_id", "")
        if doc_id and doc_id not in docs:
            docs[doc_id] = {
                "title": p.get("title", ""),
                "namespace": p.get("namespace", ""),
                "wiki_url": p.get("wiki_url", ""),
            }
    return docs


async def get_doc_content(client: AsyncQdrantClient, document_id: str) -> str:
    """Joins all chunks of a document into text, up to MAX_CONTENT_LEN characters."""
    records = await _scroll_all(
        client,
        ["content", "chunk_sequence", "section_heading"],
        scroll_filter=Filter(
            must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))]
        ),
    )
    records.sort(key=lambda x: (x.payload or {}).get("chunk_sequence", 0))

    parts: list[str] = []
    total = 0
    for pt in records:
        p = pt.payload or {}
        heading = p.get("section_heading", "")
        content = p.get("content", "")
        part = f"[{heading}]\n{content}" if heading else content
        if total + len(part) > MAX_CONTENT_LEN:
            remaining = MAX_CONTENT_LEN - total
            if remaining > 100:
                parts.append(part[:remaining])
            break
        parts.append(part)
        total += len(part)

    return "\n\n".join(parts)


def _parse_qa_json(raw: str, n: int) -> list[dict]:
    """Parses JSON returned by Qwen, which may be wrapped in ```json fences."""
    clean = re.sub(r"```(?:json)?\s*", "", raw).replace("```", "").strip()

    for text in [clean, raw]:
        try:
            data = json.loads(text)
            if isinstance(data, list):
                pairs = [
                    {
                        "question": d.get("question", "").strip(),
                        "answer": d.get("answer", "").strip(),
                    }
                    for d in data
                    if isinstance(d, dict) and d.get("question") and d.get("answer")
                ]
                if pairs:
                    return pairs[:n]
        except (json.JSONDecodeError, TypeError):
            pass

    # fallback: look for [...] anywhere in the text
    m = re.search(r"\[.*?\]", clean, re.DOTALL)
    if m:
        try:
            data = json.loads(m.group())
            if isinstance(data, list):
                return [
                    {
                        "question": d.get("question", "").strip(),
                        "answer": d.get("answer", "").strip(),
                    }
                    for d in data
                    if isinstance(d, dict) and d.get("question") and d.get("answer")
                ][:n]
        except (json.JSONDecodeError, TypeError):
            pass

    return []


async def generate_qa_pairs(
    http_client: httpx.AsyncClient,
    title: str,
    content: str,
    n: int = 2,
) -> list[dict]:
    """Generates n Q&A pairs with Qwen for the given document content."""
    prompt = _QA_PROMPT.format(n=n, title=title, content=content)

    resp = await http_client.post(
        f"{OLLAMA_BASE_URL}/api/chat",
        json={
            "model": LLM_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "think": False,
            "options": {"temperature": 0.3, "num_predict": 512, "num_ctx": 4096},
        },
    )
    resp.raise_for_status()
    raw = resp.json().get("message", {}).get("content", "").strip()
    return _parse_qa_json(raw, n)


async def main() -> None:
    random.seed(RANDOM_SEED)
    print("=== Building the RAG evaluation dataset ===\n")

    qdrant = AsyncQdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    http_client = httpx.AsyncClient(timeout=httpx.Timeout(180.0))

    try:
        print("Loading the document list from Qdrant...")
        all_docs = await get_unique_documents(qdrant)
        print(f"Found {len(all_docs)} distinct documents\n")

        sampled_ids = random.sample(list(all_docs.keys()), min(N_DOCS, len(all_docs)))

        dataset: list[dict] = []
        skipped = 0

        for i, doc_id in enumerate(sampled_ids, 1):
            meta = all_docs[doc_id]
            title = meta["title"] or doc_id.split(":")[-1]
            print(f"[{i:2d}/{N_DOCS}] {doc_id[:65]}")

            content = await get_doc_content(qdrant, doc_id)
            if len(content) < MIN_CONTENT_LEN:
                print(f"  -> too short ({len(content)} chars), skipping\n")
                skipped += 1
                continue

            try:
                pairs = await generate_qa_pairs(http_client, title, content, N_QUESTIONS)
            except Exception as exc:
                print(f"  -> generation failed: {exc}\n")
                skipped += 1
                continue

            if not pairs:
                print(f"  -> could not parse the JSON returned by Qwen\n")
                skipped += 1
                continue

            for j, qa in enumerate(pairs[:N_QUESTIONS], 1):
                entry = {
                    "id": str(uuid.uuid4()),
                    "question": qa["question"],
                    "ground_truth_answer": qa["answer"],
                    "source_document_id": doc_id,
                    "source_wiki_url": meta["wiki_url"],
                    "source_namespace": meta["namespace"],
                    "source_title": title,
                    "source_content_excerpt": content[:500],
                }
                dataset.append(entry)
                print(f"  Q{j}: {qa['question'][:80]}")
            print()

    finally:
        await qdrant.close()
        await http_client.aclose()

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)

    print("=" * 60)
    print(f"Dataset written to: {OUTPUT_FILE}")
    print(f"Entries: {len(dataset)} (from {N_DOCS - skipped} of {N_DOCS} documents)")
    if skipped:
        print(f"Skipped: {skipped} documents")


if __name__ == "__main__":
    asyncio.run(main())
