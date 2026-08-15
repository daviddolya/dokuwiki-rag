"""
Indexes wiki-data/pages/ into Qdrant.
Run from the project root: python indexer/run_indexing.py [--no-context]
"""

import argparse
import io
import os
import sys
import time
import logging
import statistics
from collections import Counter
from pathlib import Path

# Windows: without this, non-ASCII output crashes stdout
if sys.stdout.encoding != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "indexer"))
sys.path.insert(0, str(ROOT / "api"))

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

import tiktoken
from parser import DokuWikiParser
from chunker import HeadingAwareChunker
from indexer import QdrantIndexer
from contextualizer import Contextualizer

OLLAMA_URL          = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
QDRANT_HOST         = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT         = int(os.getenv("QDRANT_PORT", "6333"))
COLLECTION          = os.getenv("QDRANT_COLLECTION", "wiki_chunks")
WIKI_BASE_URL       = os.getenv("WIKI_BASE_URL", "http://wiki.example.com")
CHUNK_SIZE          = int(os.getenv("CHUNK_SIZE", "512"))
CHUNK_OVERLAP_PCT   = float(os.getenv("CHUNK_OVERLAP_PCT", "0.15"))
CHUNK_OVERLAP       = int(CHUNK_SIZE * CHUNK_OVERLAP_PCT)
EMBED_BATCH_SIZE    = int(os.getenv("EMBED_BATCH_SIZE", "16"))
SPARSE_VOCAB_SIZE   = int(os.getenv("SPARSE_VOCAB_SIZE", "30000"))
OLLAMA_TIMEOUT      = float(os.getenv("OLLAMA_TIMEOUT", "120"))
EMBED_TIMEOUT       = float(os.getenv("INDEXER_EMBED_TIMEOUT", "300"))

# Contextualizer
CONTEXT_MODEL       = os.getenv("CONTEXT_MODEL", "qwen3:8b")
CONTEXT_TEMPERATURE = float(os.getenv("CONTEXT_TEMPERATURE", "0.1"))
CONTEXT_MAX_TOKENS  = int(os.getenv("CONTEXT_MAX_TOKENS", "100"))
CONTEXT_CHUNK_CHARS = int(os.getenv("CONTEXT_CHUNK_CHARS", "500"))
LLM_DISABLE_THINKING = os.getenv("LLM_DISABLE_THINKING", "true").lower() == "true"

PROMPTS_DIR = Path(os.getenv("PROMPTS_DIR", str(ROOT / "prompts")))

WIKI_DATA_PATH = Path(os.getenv("WIKI_DATA_PATH", "/wiki-data/pages"))


def _load_prompt(name: str) -> str:
    """Loads a prompt from disk. Fails fast if the file is missing."""
    path = PROMPTS_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    return path.read_text(encoding="utf-8").strip()

logging.basicConfig(
    level=logging.WARNING,
    format="%(levelname)s  %(name)s  %(message)s",
    stream=sys.stderr,
)

_ENCODER = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(_ENCODER.encode(text))


def banner(msg: str) -> None:
    print(f"\n{'─' * 52}\n  {msg}\n{'─' * 52}")


def main() -> None:
    arg_parser = argparse.ArgumentParser(description="DokuWiki RAG Indexer")
    arg_parser.add_argument(
        "--no-context", action="store_true",
        help="Skip contextual retrieval (no LLM context for chunks)",
    )
    arg_parser.add_argument(
        "--limit", type=int, default=0,
        help="Limit how many documents are indexed (0 = all)",
    )
    args = arg_parser.parse_args()
    use_context = not args.no_context
    doc_limit = args.limit

    t_total = time.perf_counter()

    total_steps = 4 if use_context else 3
    banner("DokuWiki RAG Indexer")
    print(f"  Source:     {WIKI_DATA_PATH}")
    print(f"  Qdrant:     {QDRANT_HOST}:{QDRANT_PORT} / {COLLECTION}")
    print(f"  Ollama:     {OLLAMA_URL}")
    print(f"  chunk_size: {CHUNK_SIZE} tok,  overlap: {CHUNK_OVERLAP} tok ({CHUNK_OVERLAP_PCT:.0%})")
    print(f"  context:    {'ON (model={})'.format(CONTEXT_MODEL) if use_context else 'OFF (--no-context)'}")

    print(f"\n[1/{total_steps}] Parsing documents...")
    t0 = time.perf_counter()

    parser = DokuWikiParser(wiki_base_url=WIKI_BASE_URL, pages_root=WIKI_DATA_PATH)
    docs = parser.parse_directory(WIKI_DATA_PATH)
    if doc_limit > 0:
        docs = docs[:doc_limit]

    t_parse = time.perf_counter() - t0
    print(f"  Documents: {len(docs)}  ({t_parse:.1f}s)")

    if not docs:
        print("  [ERROR] No documents found. Check WIKI_DATA_PATH.")
        sys.exit(1)

    print(f"\n[2/{total_steps}] Chunking...")
    t0 = time.perf_counter()

    chunker = HeadingAwareChunker(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    all_chunks = []
    chunks_per_doc: list[int] = []

    for doc in docs:
        doc_chunks = chunker.chunk_document(doc)
        all_chunks.extend(doc_chunks)
        chunks_per_doc.append(len(doc_chunks))

    t_chunk = time.perf_counter() - t0
    print(f"  Chunks total: {len(all_chunks)}  ({t_chunk:.1f}s)")

    if not all_chunks:
        print("  [ERROR] No chunks produced. Check wiki-data/pages/.")
        sys.exit(1)

    # Contextual retrieval - the LLM writes a context blurb for every chunk
    t_context = 0.0
    if use_context:
        step_ctx = 3
        step_idx = 4
        print(f"\n[{step_ctx}/{total_steps}] Contextualisation of {len(all_chunks)} chunks...")
        t0 = time.perf_counter()

        context_prompt = _load_prompt("contextualizer.txt")
        ctx = Contextualizer(
            ollama_base_url=OLLAMA_URL,
            model=CONTEXT_MODEL,
            prompt_template=context_prompt,
            timeout=OLLAMA_TIMEOUT,
            temperature=CONTEXT_TEMPERATURE,
            max_tokens=CONTEXT_MAX_TOKENS,
            chunk_chars=CONTEXT_CHUNK_CHARS,
            disable_thinking=LLM_DISABLE_THINKING,
        )
        all_chunks = ctx.contextualize_batch(all_chunks, batch_size=50)

        t_context = time.perf_counter() - t0
        ctx_count = sum(1 for c in all_chunks if c.context_prefix)
        print(f"  With context: {ctx_count}/{len(all_chunks)}  ({t_context:.1f}s)")
    else:
        step_idx = 3

    print(f"\n[{step_idx}/{total_steps}] Indexing into Qdrant...")
    t0 = time.perf_counter()

    idx = QdrantIndexer(
        qdrant_host=QDRANT_HOST,
        qdrant_port=QDRANT_PORT,
        ollama_base_url=OLLAMA_URL,
        collection_name=COLLECTION,
        embed_batch_size=EMBED_BATCH_SIZE,
        embed_timeout=EMBED_TIMEOUT,
        sparse_vocab_size=SPARSE_VOCAB_SIZE,
    )
    idx.recreate_collection()
    indexed = idx.index_chunks(all_chunks)
    t_index = time.perf_counter() - t0
    t_total_elapsed = time.perf_counter() - t_total

    banner("Statistics")

    chunk_tokens = [count_tokens(c.content) for c in all_chunks]
    print(f"  Documents:            {len(docs)}")
    print(f"  Chunks total:         {len(all_chunks)}")
    print(f"  Indexed:              {indexed}")

    print(f"\n  Chunks per document:")
    print(f"    mean:       {statistics.mean(chunks_per_doc):.1f}")
    print(f"    median:     {statistics.median(chunks_per_doc):.0f}")
    print(f"    max:        {max(chunks_per_doc)}")
    print(f"    1 chunk:    {sum(1 for c in chunks_per_doc if c == 1)} documents")

    print(f"\n  Tokens per chunk:")
    print(f"    mean:       {statistics.mean(chunk_tokens):.0f}")
    print(f"    median:     {statistics.median(chunk_tokens):.0f}")
    print(f"    max:        {max(chunk_tokens)}")
    print(f"    > 512 tok:  {sum(1 for t in chunk_tokens if t > CHUNK_SIZE)}")

    type_dist = Counter(c.chunk_type for c in all_chunks)
    print(f"\n  By type: {dict(type_dist)}")

    ns_dist = Counter(c.namespace for c in all_chunks)
    print(f"\n  Top 5 namespaces:")
    for ns, cnt in ns_dist.most_common(5):
        print(f"    {ns:<45} {cnt:>4} chunks")

    print(f"\n  Timing:")
    print(f"    Parsing:           {t_parse:.1f}s")
    print(f"    Chunking:          {t_chunk:.2f}s")
    if use_context:
        print(f"    Contextualisation: {t_context:.1f}s")
    print(f"    Indexing:          {t_index:.1f}s")
    print(f"    Total:             {t_total_elapsed:.1f}s")
    print(f"    Speed:             {indexed / max(t_index, 0.1):.0f} chunks/s")

    if indexed < len(all_chunks):
        failed = len(all_chunks) - indexed
        print(f"\n  [WARN] Failed to index: {failed} chunks (see stderr)")

    print()


if __name__ == "__main__":
    main()
