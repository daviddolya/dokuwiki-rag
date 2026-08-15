"""
Search smoke test against an indexed Qdrant collection.

Runs 5 queries of different kinds and shows the top-5 results:
  score | namespace | title | section | content[:100]

Search: hybrid (dense + sparse RRF), exactly as the production API does it.
Also shows dense-only and sparse-only separately for comparison.

Run: python scripts/test_search.py
"""

import io
import re
import sys
import time
from pathlib import Path
from dataclasses import dataclass

# Windows UTF-8
if sys.stdout.encoding != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "indexer"))
sys.path.insert(0, str(ROOT / "api"))

import httpx
from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

import os
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Prefetch, FusionQuery, Fusion, SparseVector,
    NamedVector, NamedSparseVector,
)

# ── Configuration ─────────────────────────────────────────────────────────────

QDRANT_HOST  = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT  = int(os.getenv("QDRANT_PORT", "6333"))
COLLECTION   = os.getenv("QDRANT_COLLECTION", "wiki_chunks")
OLLAMA_URL   = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
EMBED_MODEL  = os.getenv("EMBED_MODEL", "bge-m3")

DENSE_LIMIT  = 50   # candidates for RRF
SPARSE_LIMIT = 50
TOP_K        = 5    # final results

SPARSE_VOCAB_SIZE = int(os.getenv("SPARSE_VOCAB_SIZE", "30000"))
# Tokenisation pattern - MUST stay identical to indexer/indexer.py and api/services/retriever.py!
_TOKEN_RE = re.compile(r"[а-яёa-z]{2,}", re.IGNORECASE)

# ── Colours ───────────────────────────────────────────────────────────────────

BOLD   = "\033[1m"
DIM    = "\033[2m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
RED    = "\033[91m"
RESET  = "\033[0m"


# ── Clients ───────────────────────────────────────────────────────────────────

qdrant = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, timeout=60)
http   = httpx.Client(timeout=httpx.Timeout(120.0))


# ── Embedding and sparse vector ───────────────────────────────────────────────

def embed(text: str) -> list[float]:
    """Dense embedding through Ollama /api/embed."""
    resp = http.post(
        f"{OLLAMA_URL}/api/embed",
        json={"model": EMBED_MODEL, "input": [text]},
    )
    resp.raise_for_status()
    vecs = resp.json().get("embeddings", [])
    if not vecs:
        raise ValueError("Ollama returned empty embeddings")
    return vecs[0]


def sparse(text: str) -> SparseVector:
    """TF sparse vector, same logic as in indexer.py."""
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        return SparseVector(indices=[], values=[])
    total = len(tokens)
    counts: dict[int, float] = {}
    for token in tokens:
        tid = abs(hash(token)) % SPARSE_VOCAB_SIZE
        counts[tid] = counts.get(tid, 0.0) + 1.0
    indices = list(counts.keys())
    values  = [v / total for v in counts.values()]
    return SparseVector(indices=indices, values=values)


# ── Search ────────────────────────────────────────────────────────────────────

@dataclass
class Hit:
    score:     float
    doc_id:    str
    namespace: str
    title:     str
    section:   str
    chunk_type: str
    content:   str


def hybrid_search(query: str, limit: int = TOP_K) -> tuple[list[Hit], float]:
    """Hybrid search: dense + sparse prefetch -> RRF fusion."""
    t0 = time.perf_counter()
    dense_vec  = embed(query)
    sparse_vec = sparse(query)
    elapsed = time.perf_counter() - t0

    results = qdrant.query_points(
        collection_name=COLLECTION,
        prefetch=[
            Prefetch(query=dense_vec,  using="dense",  limit=DENSE_LIMIT),
            Prefetch(query=sparse_vec, using="sparse", limit=SPARSE_LIMIT),
        ],
        query=FusionQuery(fusion=Fusion.RRF),
        limit=limit,
        with_payload=True,
    )

    hits = []
    for pt in results.points:
        p = pt.payload or {}
        hits.append(Hit(
            score      = round(pt.score, 4),
            doc_id     = p.get("document_id", ""),
            namespace  = p.get("namespace", ""),
            title      = p.get("title", ""),
            section    = p.get("section_heading", ""),
            chunk_type = p.get("chunk_type", "text"),
            content    = p.get("content", ""),
        ))
    return hits, elapsed


def dense_search(query: str, limit: int = TOP_K) -> list[Hit]:
    """Dense-only search - returns the true cosine similarity score."""
    dense_vec = embed(query)
    results = qdrant.search(
        collection_name=COLLECTION,
        query_vector=NamedVector(name="dense", vector=dense_vec),
        limit=limit,
        with_payload=True,
    )
    hits = []
    for pt in results:
        p = pt.payload or {}
        hits.append(Hit(
            score      = round(pt.score, 4),
            doc_id     = p.get("document_id", ""),
            namespace  = p.get("namespace", ""),
            title      = p.get("title", ""),
            section    = p.get("section_heading", ""),
            chunk_type = p.get("chunk_type", "text"),
            content    = p.get("content", ""),
        ))
    return hits


def sparse_search(query: str, limit: int = TOP_K) -> list[Hit]:
    """Sparse-only (BM25-like) search - TF*IDF score."""
    sparse_vec = sparse(query)
    if not sparse_vec.indices:
        return []
    results = qdrant.search(
        collection_name=COLLECTION,
        query_vector=NamedSparseVector(name="sparse", vector=sparse_vec),
        limit=limit,
        with_payload=True,
    )
    hits = []
    for pt in results:
        p = pt.payload or {}
        hits.append(Hit(
            score      = round(pt.score, 4),
            doc_id     = p.get("document_id", ""),
            namespace  = p.get("namespace", ""),
            title      = p.get("title", ""),
            section    = p.get("section_heading", ""),
            chunk_type = p.get("chunk_type", "text"),
            content    = p.get("content", ""),
        ))
    return hits


# ── Display ───────────────────────────────────────────────────────────────────

def fmt_score(score: float, is_top: bool = False) -> str:
    """Colour formatting for a score."""
    if is_top:
        return f"{GREEN}{BOLD}{score:.4f}{RESET}"
    if score >= 0.005:
        return f"{YELLOW}{score:.4f}{RESET}"
    return f"{DIM}{score:.4f}{RESET}"


def print_hits(hits: list[Hit], label: str = "") -> None:
    if label:
        print(f"  {DIM}{label}{RESET}")
    if not hits:
        print(f"  {DIM}(no results){RESET}")
        return
    top_score = hits[0].score
    for i, h in enumerate(hits, 1):
        score_str = fmt_score(h.score, i == 1)
        ns_short  = h.namespace.split(":")[-1] if h.namespace else "-"
        title     = h.title[:30] if h.title else "-"
        section   = (h.section[:35] + "...") if len(h.section) > 35 else h.section or "-"
        snippet   = h.content[:100].replace("\n", " ")
        type_tag  = f" [{h.chunk_type}]" if h.chunk_type != "text" else ""
        print(f"  {i}. {score_str}  {CYAN}{ns_short:<18}{RESET}  \"{title}\"")
        print(f"     § {section}{type_tag}")
        print(f"     {DIM}{snippet}{RESET}")


def section_header(n: int, label: str, query: str) -> None:
    line = "═" * 60
    print(f"\n{line}")
    print(f"  {BOLD}Query {n}: {label}{RESET}")
    print(f"  {CYAN}\"{query}\"{RESET}")
    print(line)


# ══════════════════════════════════════════════════════════════════════════════
# Test queries. They stay in Russian on purpose: the corpus is Russian and the
# sparse TF-hash vector is built from Russian tokens. See tests/fixtures/README.md.
# ══════════════════════════════════════════════════════════════════════════════

QUERIES = [
    {
        "n":     1,
        "label": "Exact query - a keyword straight from the wiki",
        "query": "Сводный отчет MES фильтр партии",
        "note":  "Expect: MES summary-report documents with Filters sections",
    },
    {
        "n":     2,
        "label": "Semantic - a paraphrased question",
        "query": "данные лабораторного анализа не появляются в таблице результатов",
        "note":  "Expect: LIMS/MES integration pages that do not contain the literal query words",
    },
    {
        "n":     3,
        "label": "Russian - a practical user question",
        "query": "как добавить новый материал в справочник содержания",
        "note":  "Expect: sections about the Материалы-Содержания reference book",
    },
    {
        "n":     4,
        "label": "English - a technical term",
        "query": "NGINX load balancer configuration upstream server",
        "note":  "Expect: sections on MES server infrastructure (balancer, NGINX)",
    },
    {
        "n":     5,
        "label": "Deliberately irrelevant query",
        "query": "рецепт борща с капустой и картошкой грибами",
        "note":  "Expect: a very low score and irrelevant results",
    },
]


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    print(f"\n{BOLD}=== RAG Search Quality Test ==={RESET}")
    print(f"Collection : {COLLECTION}  ({qdrant.get_collection(COLLECTION).points_count} points)")
    print(f"Embed model: {EMBED_MODEL}  (via {OLLAMA_URL})")
    print(f"Top-K      : {TOP_K}   |   Dense prefetch: {DENSE_LIMIT}  Sparse prefetch: {SPARSE_LIMIT}")

    # Keep (label, rrf_top1, cosine_top1) for the summary table
    summary: list[tuple[str, float, float]] = []

    for cfg in QUERIES:
        section_header(cfg["n"], cfg["label"], cfg["query"])
        print(f"  {DIM}▸ {cfg['note']}{RESET}\n")

        # Hybrid RRF
        try:
            hybrid_hits, t = hybrid_search(cfg["query"])
        except Exception as exc:
            print(f"  {RED}[ERROR] {exc}{RESET}")
            continue

        print_hits(hybrid_hits, label=f"── Hybrid (dense+sparse RRF)  [{t:.2f}s] ──")

        # Dense-only and sparse-only, top-3, compact
        try:
            d_hits = dense_search(cfg["query"], limit=3)
            s_hits = sparse_search(cfg["query"], limit=3)
        except Exception as exc:
            print(f"\n  {DIM}[single-mode: {exc}]{RESET}")
            d_hits, s_hits = [], []

        if d_hits:
            print(f"\n  {DIM}── Dense cosine similarity (top-3) ──{RESET}")
            for i, h in enumerate(d_hits, 1):
                section = (h.section[:32] + "...") if len(h.section) > 32 else h.section or "-"
                # Scale: >0.7 excellent, 0.5-0.7 good, <0.5 weak
                sc_col = GREEN if h.score > 0.7 else (YELLOW if h.score > 0.5 else RED)
                print(f"  {i}. {sc_col}{h.score:.4f}{RESET}  {h.namespace.split(':')[-1]:<16}  § {section}")

        if s_hits:
            print(f"\n  {DIM}── Sparse BM25-like (top-3) ──{RESET}")
            for i, h in enumerate(s_hits, 1):
                section = (h.section[:32] + "...") if len(h.section) > 32 else h.section or "-"
                print(f"  {i}. {fmt_score(h.score)}  {h.namespace.split(':')[-1]:<16}  § {section}")

        cosine_top1 = d_hits[0].score if d_hits else 0.0
        if hybrid_hits:
            summary.append((cfg["query"][:42], hybrid_hits[0].score, cosine_top1))

    # ── Summary table ─────────────────────────────────────────────────────────
    print(f"\n{'═' * 64}")
    print(f"  {BOLD}Search quality summary{RESET}")
    print(f"  {DIM}RRF score: rank-based (1/(1+rank)); not comparable across queries{RESET}")
    print(f"  {DIM}Cosine:    true similarity [-1..1] - the key relevance indicator{RESET}")
    print(f"{'─' * 64}")
    print(f"  {'#':<3} {'Cosine':>7}  {'RRF':>7}  Query")
    print(f"{'─' * 64}")

    for i, (q, rrf, cos) in enumerate(summary, 1):
        cos_col = GREEN if cos > 0.7 else (YELLOW if cos > 0.5 else RED)
        is_last = (i == len(QUERIES))
        marker  = f"{RED}<- IRREL{RESET}" if is_last else ""
        print(f"  {i:<3} {cos_col}{cos:.4f}{RESET}   {rrf:.4f}   {q}  {marker}")

    print(f"{'═' * 64}")

    if len(summary) == len(QUERIES):
        cosines = [c for _, _, c in summary]
        rel_avg = sum(cosines[:4]) / 4
        irrel   = cosines[4]
        ratio   = rel_avg / irrel if irrel > 0 else float("inf")
        status  = f"{GREEN}OK{RESET}" if ratio > 1.2 else f"{RED}WARN - weak separation{RESET}"
        print(f"\n  Mean cosine (relevant, 1-4):   {rel_avg:.4f}")
        print(f"  Cosine of the irrelevant (#5): {irrel:.4f}")
        print(f"  Ratio:                             {ratio:.2f}x  [{status}]")
        print(f"\n  {DIM}Reading the cosine (BGE-M3):{RESET}")
        print(f"  {DIM}  > 0.80    - very high relevance{RESET}")
        print(f"  {DIM}  0.65-0.80 - good relevance{RESET}")
        print(f"  {DIM}  0.50-0.65 - moderate relevance{RESET}")
        print(f"  {DIM}  < 0.50    - weak or irrelevant{RESET}")

    print()


if __name__ == "__main__":
    main()
