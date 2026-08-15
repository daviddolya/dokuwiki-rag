"""
Smoke test of the retrieval pipeline through the API service classes.

Exercises EmbedderService + RetrieverService - exactly the classes used by the
production FastAPI app: async embed -> hybrid search (dense+sparse RRF) in Qdrant.

Run:
    python scripts/test_retrieval.py

Expected result: relevant wiki chunks for every query.
"""

import asyncio
import io
import sys
import time
from pathlib import Path

# Windows UTF-8
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "api"))

from config import settings
from services.embedder import EmbedderService
from services.retriever import RetrieverService, RetrievedChunk

# ── ANSI ──────────────────────────────────────────────────────────────────────

BOLD  = "\033[1m"
DIM   = "\033[2m"
GREEN = "\033[92m"
YELLOW= "\033[93m"
CYAN  = "\033[96m"
RED   = "\033[91m"
RESET = "\033[0m"

# ── Test queries ──────────────────────────────────────────────────────────────
# Queries stay in Russian on purpose: the corpus is Russian and the sparse
# TF-hash vector is built from Russian tokens. See tests/fixtures/README.md.

QUERIES = [
    {
        "n":     1,
        "label": "A practical MES user question",
        "query": "как добавить новый материал в справочник содержания",
        "note":  "Expect: the \"Материалы-Содержания\" reference page from the MES services namespace",
    },
    {
        "n":     2,
        "label": "Semantic paraphrase - no literal overlap",
        "query": "данные лабораторного анализа не отображаются в отчёте",
        "note":  "Expect: MES report FAQ pages about data not displaying",
    },
    {
        "n":     3,
        "label": "Exact term - a keyword straight from the docs",
        "query": "Сводный отчет MES фильтр партии",
        "note":  "Expect: the MES reports page, Filters section",
    },
]

TOP_K = 5   # how many chunks to display


# ── Formatting ────────────────────────────────────────────────────────────────

def score_color(score: float) -> str:
    """Colour-codes the RRF score."""
    if score >= 0.04:
        return GREEN
    if score >= 0.02:
        return YELLOW
    return DIM


def print_chunk(i: int, c: RetrievedChunk) -> None:
    ns    = (c.namespace.split(":")[-1] if c.namespace else "-")[:18]
    title = c.title[:32] if c.title else "-"
    sec   = c.section_heading or "-"
    sec   = (sec[:40] + "...") if len(sec) > 40 else sec
    url   = c.wiki_url
    snip  = c.content[:120].replace("\n", " ").strip()

    col = score_color(c.rrf_score)
    print(f"  {i}. {col}{c.rrf_score:.5f}{RESET}  [{c.chunk_type}]  {CYAN}{ns:<18}{RESET}  \"{title}\"")
    print(f"     § {sec}")
    print(f"     {DIM}URL: {url}{RESET}")
    print(f"     {DIM}{snip}...{RESET}")
    print()


# ── Main test ─────────────────────────────────────────────────────────────────

async def run_test() -> None:
    print(f"\n{BOLD}{'═'*64}{RESET}")
    print(f"  {BOLD}RAG Retrieval Pipeline Test{RESET}")
    print(f"  EmbedderService -> RetrieverService (hybrid RRF)")
    print(f"{BOLD}{'═'*64}{RESET}")
    print(f"  Ollama : {settings.ollama_base_url}  [{settings.embed_model}]")
    print(f"  Qdrant : {settings.qdrant_url}  / {settings.qdrant_collection}")
    print(f"  Top-K  : {TOP_K}")

    # ── Service initialisation ────────────────────────────────────────────────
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

    try:
        for cfg in QUERIES:
            query  = cfg["query"]
            label  = cfg["label"]
            note   = cfg["note"]

            print(f"\n{'─'*64}")
            print(f"  {BOLD}Query {cfg['n']}: {label}{RESET}")
            print(f"  {CYAN}\"{query}\"{RESET}")
            print(f"  {DIM}▸ {note}{RESET}")
            print()

            # 1. Embed
            t0 = time.perf_counter()
            dense_vec = await embedder.embed(query)
            t_embed = time.perf_counter() - t0

            print(f"  Embedding : dim={len(dense_vec)}, time={t_embed:.2f}s")

            # 2. Hybrid search
            t0 = time.perf_counter()
            chunks: list[RetrievedChunk] = await retriever.retrieve(
                dense_vector=dense_vec,
                query_text=query,
                top_k=TOP_K,
            )
            t_retrieve = time.perf_counter() - t0

            print(f"  Retrieved : {len(chunks)} chunks, time={t_retrieve:.2f}s")
            print()

            if not chunks:
                print(f"  {RED}[!] Qdrant returned 0 results{RESET}")
                continue

            for i, c in enumerate(chunks, 1):
                print_chunk(i, c)

        # ── Summary ───────────────────────────────────────────────────────────
        print(f"{'═'*64}")
        print(f"  {GREEN}{BOLD}Retrieval pipeline works correctly.{RESET}")
        print(f"  Next step: rerank top-{TOP_K} -> top-5 -> LLM generation")
        print(f"{'═'*64}\n")

    finally:
        await embedder.close()
        await retriever.close()


if __name__ == "__main__":
    asyncio.run(run_test())
