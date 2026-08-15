"""
Side-by-side comparison of two reranker implementations.

For each of the 3 queries:
  1. Hybrid search (top-20 candidates)
  2. NoneReranker  -> top-5 (ordered by rrf_score)
  3. LLMReranker   -> top-5 (Qwen rescores 0-10 and reorders)
  4. Side-by-side: what moved?

Run:
    python scripts/test_reranker.py
"""

import asyncio
import copy
import io
import sys
import time
from pathlib import Path

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "api"))

from config import settings
from services.embedder import EmbedderService
from services.retriever import RetrieverService, RetrievedChunk
from services.reranker import NoneReranker, LLMReranker

_PROMPTS_DIR = ROOT / "prompts"


def _load_prompt(name: str) -> str:
    path = _PROMPTS_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    return path.read_text(encoding="utf-8").strip()

# ── ANSI ──────────────────────────────────────────────────────────────────────

BOLD   = "\033[1m"
DIM    = "\033[2m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
BLUE   = "\033[94m"
RED    = "\033[91m"
RESET  = "\033[0m"

# ── Test queries ──────────────────────────────────────────────────────────────
# Queries stay in Russian on purpose - see tests/fixtures/README.md.

QUERIES = [
    {
        "n":    1,
        "label": "A practical question - MES reference book",
        "query": "как добавить новый материал в справочник содержания",
    },
    {
        "n":    2,
        "label": "Semantic paraphrase",
        "query": "данные лабораторного анализа не отображаются в отчёте",
    },
    {
        "n":    3,
        "label": "Exact term",
        "query": "Сводный отчет MES фильтр партии",
    },
]

RETRIEVE_TOP_K = 20   # candidates fed to the reranker
RERANK_TOP_N   = 5    # final results


# ── Output ────────────────────────────────────────────────────────────────────

def chunk_label(c: RetrievedChunk) -> str:
    """Short chunk label: title + section."""
    title = c.title[:28] if c.title else "-"
    sec   = c.section_heading or ""
    sec   = sec[:28] if sec else "-"
    return f"{title}  §  {sec}"


def print_ranked(chunks: list[RetrievedChunk], score_field: str = "rrf_score") -> None:
    for i, c in enumerate(chunks, 1):
        score = getattr(c, score_field)
        sc_col = GREEN if score >= 0.04 else (YELLOW if score >= 0.02 else DIM)
        label = chunk_label(c)
        print(f"    {i}. {sc_col}{score:.4f}{RESET}  {label}")


def print_comparison(
    none_chunks: list[RetrievedChunk],
    llm_chunks: list[RetrievedChunk],
    llm_raw_scores: list[float] | None = None,
) -> None:
    """
    Side-by-side comparison of the two lists.
    Positions whose order changed are marked.
    """
    # Build a chunk_id -> position map for the none-list
    none_pos = {c.chunk_id: i + 1 for i, c in enumerate(none_chunks)}

    print(f"    {'Rank':<5}  {'LLM score':>9}  {'RRF score':>9}  {'↕':>4}  Source")
    print(f"    {'-'*80}")

    for i, c in enumerate(llm_chunks, 1):
        llm_score = round(c.rerank_score, 4)
        rrf_score = round(c.rrf_score, 4)
        old_rank  = none_pos.get(c.chunk_id)

        if old_rank is None:
            movement = f"{RED}new{RESET}"
        elif old_rank == i:
            movement = f"{DIM}  ={RESET}"
        elif old_rank > i:
            movement = f"{GREEN}↑{old_rank-i:+d}{RESET}"
        else:
            movement = f"{YELLOW}↓{old_rank-i:+d}{RESET}"

        llm_col = GREEN if llm_score >= 0.7 else (YELLOW if llm_score >= 0.4 else DIM)
        print(
            f"    {i}. {llm_col}{llm_score:.4f}{RESET}"
            f"  {DIM}{rrf_score:.4f}{RESET}"
            f"  {movement:<12}"
            f"  {chunk_label(c)}"
        )


# ── Main test ─────────────────────────────────────────────────────────────────

async def run_test() -> None:
    print(f"\n{BOLD}{'═'*70}{RESET}")
    print(f"  {BOLD}Reranker Comparison Test{RESET}  -  NoneReranker vs LLMReranker")
    print(f"  Qdrant: {settings.qdrant_collection}  |  LLM: {settings.llm_model}")
    print(f"  Retrieve top-{RETRIEVE_TOP_K}  ->  Rerank top-{RERANK_TOP_N}")
    print(f"{BOLD}{'═'*70}{RESET}")

    embedder  = EmbedderService(
        settings.ollama_base_url, settings.embed_model,
        timeout=settings.ollama_timeout,
    )
    retriever = RetrieverService(
        settings.qdrant_host, settings.qdrant_port,
        settings.qdrant_collection,
        prefetch_limit=RETRIEVE_TOP_K,
        timeout=settings.qdrant_timeout,
        sparse_vocab_size=settings.sparse_vocab_size,
    )
    none_reranker = NoneReranker()
    reranker_prompt = _load_prompt("reranker_score.txt")
    llm_reranker  = LLMReranker(
        ollama_base_url=settings.ollama_base_url,
        model=settings.llm_model,
        system_prompt=reranker_prompt,
        max_chunk_chars=settings.reranker_max_chunk_chars,
        timeout=settings.ollama_generate_timeout,
    )

    try:
        for cfg in QUERIES:
            query = cfg["query"]
            print(f"\n{'─'*70}")
            print(f"  {BOLD}Query {cfg['n']}: {cfg['label']}{RESET}")
            print(f"  {CYAN}\"{query}\"{RESET}\n")

            # ── Embed + Retrieve ───────────────────────────────────────────────
            t0 = time.perf_counter()
            dense_vec = await embedder.embed(query)
            candidates: list[RetrievedChunk] = await retriever.retrieve(
                dense_vector=dense_vec,
                query_text=query,
                top_k=RETRIEVE_TOP_K,
            )
            t_base = time.perf_counter() - t0
            print(f"  Embed+Retrieve: {len(candidates)} candidates, {t_base:.2f}s\n")

            # ── NoneReranker ───────────────────────────────────────────────────
            # deepcopy so LLMReranker does not mutate the same objects
            none_input = copy.deepcopy(candidates)
            t0 = time.perf_counter()
            none_result = await none_reranker.rerank(query, none_input, top_k=RERANK_TOP_N)
            t_none = time.perf_counter() - t0

            print(f"  {BLUE}{BOLD}A) NoneReranker{RESET}  ({t_none:.3f}s)  - ordered by rrf_score:")
            print_ranked(none_result, "rrf_score")

            # ── LLMReranker ────────────────────────────────────────────────────
            llm_input = copy.deepcopy(candidates)
            print(f"\n  {YELLOW}{BOLD}B) LLMReranker{RESET}  (Qwen {settings.llm_model})  - expect ~10-40s...")
            t0 = time.perf_counter()
            llm_result = await llm_reranker.rerank(query, llm_input, top_k=RERANK_TOP_N)
            t_llm = time.perf_counter() - t0
            print(f"     Done in {t_llm:.1f}s")

            # ── Comparison ─────────────────────────────────────────────────────
            print(f"\n  {BOLD}Comparison (LLM score | RRF score | movement | source):{RESET}")
            print_comparison(none_result, llm_result)

            # Did the order change?
            none_ids = [c.chunk_id for c in none_result]
            llm_ids  = [c.chunk_id for c in llm_result]
            if none_ids == llm_ids:
                print(f"\n  {DIM}[=] Order unchanged{RESET}")
            else:
                changed = sum(1 for a, b in zip(none_ids, llm_ids) if a != b)
                print(f"\n  {GREEN}[↕] {changed}/{RERANK_TOP_N} chunks moved{RESET}")

    finally:
        await embedder.close()
        await retriever.close()
        await llm_reranker.close()

    print(f"\n{'═'*70}")
    print(f"  {BOLD}Summary:{RESET}")
    print(f"  NoneReranker -> order = RRF (rank-based, ~0 ms extra latency)")
    print(f"  LLMReranker  -> order = Qwen relevance score (semantic quality)")
    print(f"  Select in .env: RERANKER_TYPE=none|llm")
    print(f"{'═'*70}\n")


if __name__ == "__main__":
    asyncio.run(run_test())
