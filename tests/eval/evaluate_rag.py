"""RAG evaluation: retrieval hit, citation accuracy, relevancy, faithfulness.

Run: python tests/eval/evaluate_rag.py --run-name run12_description
"""

import argparse
import asyncio
import io
import json
import os
import re
import sys
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent.parent / ".env")

import httpx

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
RETRIEVAL_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", "10"))

DATASET_FILE = Path(__file__).parent / "dataset.json"

_RELEVANCY_PROMPT = """\
Score from 0 to 10 how completely the answer addresses the question asked.
10 = complete and accurate, 0 = off topic, empty, or "I do not know".
Reply with ONE number from 0 to 10 and nothing else.

Question: {question}
Answer: {answer}

Score (0-10):"""

_FAITHFULNESS_PROMPT = """\
Score from 0 to 10 how strictly the answer is grounded in the provided sources ONLY.
10 = every claim is supported by the sources, 0 = much of it comes from elsewhere.
Lower the score for facts that are absent from the sources.
Reply with ONE number from 0 to 10 and nothing else.

Sources:
{context}

Answer: {answer}

Score (0-10):"""


MAX_RETRIES = int(os.getenv("EVAL_MAX_RETRIES", "3"))
RETRY_DELAY = float(os.getenv("EVAL_RETRY_DELAY", "10"))


async def _request_with_retry(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    **kwargs,
) -> httpx.Response:
    """HTTP request with retries on 503, i.e. when Ollama is saturated."""
    for attempt in range(1, MAX_RETRIES + 1):
        resp = await client.request(method, url, **kwargs)
        if resp.status_code != 503:
            resp.raise_for_status()
            return resp
        if attempt < MAX_RETRIES:
            print(f"  <- 503, retry {attempt}/{MAX_RETRIES} in {RETRY_DELAY:.0f}s...")
            await asyncio.sleep(RETRY_DELAY)
    resp.raise_for_status()
    return resp  # unreachable: raise_for_status will have thrown


async def api_chat(client: httpx.AsyncClient, question: str) -> dict:
    resp = await _request_with_retry(
        client, "POST", f"{API_BASE_URL}/api/chat",
        json={"question": question, "history": []},
    )
    return resp.json()


async def api_search(client: httpx.AsyncClient, question: str, top_k: int) -> list[dict]:
    resp = await _request_with_retry(
        client, "POST", f"{API_BASE_URL}/api/search",
        json={"query": question, "top_k": top_k},
    )
    return resp.json().get("results", [])


async def llm_judge(client: httpx.AsyncClient, prompt: str) -> float:
    """Qwen assigns a score from 0 to 10."""
    resp = await client.post(
        f"{OLLAMA_BASE_URL}/api/chat",
        json={
            "model": LLM_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "think": False,
            "options": {"temperature": 0.0, "num_predict": 8, "num_ctx": 4096},
        },
    )
    resp.raise_for_status()
    raw = resp.json().get("message", {}).get("content", "").strip()
    m = re.search(r"\b(\d+(?:\.\d+)?)\b", raw)
    if m:
        return min(max(float(m.group(1)), 0.0), 10.0)
    return 5.0  # fallback when parsing fails


def _urls_match(url_a: str, url_b: str) -> bool:
    return url_a.strip().rstrip("/").lower() == url_b.strip().rstrip("/").lower()


async def evaluate_entry(
    http_client: httpx.AsyncClient,
    entry: dict,
    idx: int,
    total: int,
) -> dict:
    """All metrics for one entry: search -> chat -> llm-judge."""
    q = entry["question"]
    source_url = entry["source_wiki_url"]

    print(f"[{idx:2d}/{total}] {q[:70]}")

    retrieval_hit = False
    try:
        search_results = await api_search(http_client, q, RETRIEVAL_TOP_K)
        retrieval_hit = any(
            _urls_match(r.get("wiki_url", ""), source_url) for r in search_results
        )
    except Exception as exc:
        print(f"  <- search error: {exc}")

    rag_resp: dict = {}
    answer = ""
    sources: list[dict] = []
    citation_accuracy = False
    skipped = False

    try:
        rag_resp = await api_chat(http_client, q)
        answer = rag_resp.get("answer", "")
        sources = rag_resp.get("sources", [])
        citation_accuracy = any(
            _urls_match(s.get("wiki_url", ""), source_url) for s in sources
        )
    except Exception as exc:
        print(f"  <- chat error: {exc}")
        skipped = True

    if skipped:
        print("  SKIPPED (excluded from the averages)")
        return {
            "id": entry["id"],
            "question": q,
            "source_document_id": entry["source_document_id"],
            "source_title": entry.get("source_title", ""),
            "source_wiki_url": source_url,
            "skipped": True,
            "retrieval_hit": retrieval_hit,
        }

    answer_for_judge = answer[:800] if answer else "No answer received"
    context = "\n---\n".join(
        f"[{i + 1}] {s.get('content_preview', '')}"
        for i, s in enumerate(sources[:3])
    ) or "No sources found"

    relevancy, faithfulness = await asyncio.gather(
        llm_judge(http_client, _RELEVANCY_PROMPT.format(
            question=q, answer=answer_for_judge
        )),
        llm_judge(http_client, _FAITHFULNESS_PROMPT.format(
            context=context[:1500], answer=answer_for_judge
        )),
    )

    latency = rag_resp.get("latency", {})
    print(
        f"  hit@{RETRIEVAL_TOP_K}={'✓' if retrieval_hit else '✗'}  "
        f"cite={'✓' if citation_accuracy else '✗'}  "
        f"rel={relevancy:.0f}/10  faith={faithfulness:.0f}/10  "
        f"gen={latency.get('generate', 0):.0f}s"
    )

    return {
        "id": entry["id"],
        "question": q,
        "source_document_id": entry["source_document_id"],
        "source_title": entry.get("source_title", ""),
        "source_wiki_url": source_url,
        "rag_answer": answer,
        "cited_urls": [s.get("wiki_url", "") for s in sources],
        "latency": latency,
        "skipped": False,
        "retrieval_hit": retrieval_hit,
        "citation_accuracy": citation_accuracy,
        "answer_relevancy": relevancy,
        "faithfulness": faithfulness,
    }


def print_summary_table(results: list[dict]) -> None:
    if not results:
        print("No results")
        return

    evaluated = [r for r in results if not r.get("skipped")]
    skipped = [r for r in results if r.get("skipped")]
    n = len(evaluated)

    if n == 0:
        print("Every question was skipped because of errors")
        return

    hit_rate = sum(1 for r in evaluated if r.get("retrieval_hit")) / n
    cite_acc = sum(1 for r in evaluated if r.get("citation_accuracy")) / n
    avg_rel = sum(r.get("answer_relevancy", 0.0) for r in evaluated) / n
    avg_faith = sum(r.get("faithfulness", 0.0) for r in evaluated) / n

    W = 72
    print("\n" + "=" * W)
    print("  FINAL RAG SYSTEM METRICS")
    print("=" * W)
    print(f"  Evaluated: {n},  skipped (503 and similar): {len(skipped)}")
    print("-" * W)

    def row(name: str, val: str, good: bool, note: str) -> None:
        mark = "✓" if good else "✗"
        print(f"  {mark}  {name:<26} {val:>8}   {note}")

    row(
        f"Retrieval Hit @{RETRIEVAL_TOP_K}",
        f"{hit_rate:.0%}",
        hit_rate >= 0.70,
        "source doc in the top-10 of hybrid search",
    )
    row(
        "Citation Accuracy",
        f"{cite_acc:.0%}",
        cite_acc >= 0.60,
        "source doc cited in the LLM answer",
    )
    row(
        "Answer Relevancy",
        f"{avg_rel:.1f}/10",
        avg_rel >= 7.0,
        "LLM judge: the answer addresses the question",
    )
    row(
        "Faithfulness",
        f"{avg_faith:.1f}/10",
        avg_faith >= 7.0,
        "LLM judge: no hallucinations beyond the sources",
    )

    print("=" * W)

    # Per-question table
    print("\n  PER-QUESTION DETAIL:")
    print(f"  {'#':>2}  {'Question':<40}  Hit  Cite  Rel  Fth")
    print("  " + "-" * (W - 2))
    for i, r in enumerate(results, 1):
        q = r.get("question", "")[:40]
        if r.get("skipped"):
            print(f"  {i:>2}  {q:<40}  {'—':^3}  {'SKIP':^4}  {'—':^3}  {'—':^3}")
            continue
        hit = "✓" if r.get("retrieval_hit") else "✗"
        cite = "✓" if r.get("citation_accuracy") else "✗"
        rel = f"{r.get('answer_relevancy', 0):.0f}"
        fth = f"{r.get('faithfulness', 0):.0f}"
        print(f"  {i:>2}  {q:<40}  {hit:^3}  {cite:^4}  {rel:^3}  {fth:^3}")

    print("  " + "-" * (W - 2))
    hit_pct = f"{hit_rate:.0%}"
    cite_pct = f"{cite_acc:.0%}"
    print(f"  {'AVG':>2}  {'':40}  {hit_pct:^3}  {cite_pct:^4}  {avg_rel:^3.0f}  {avg_faith:^3.0f}")
    print("=" * W)


async def main(run_name: str) -> None:
    results_file = Path(__file__).parent / f"results_{run_name}.json"

    if not DATASET_FILE.exists():
        print(f"Dataset not found: {DATASET_FILE}")
        print("Build it first: python tests/eval/create_dataset.py")
        sys.exit(1)

    with open(DATASET_FILE, encoding="utf-8") as f:
        dataset: list[dict] = json.load(f)

    print(f"=== Evaluating the RAG system ({len(dataset)} questions) ===")
    print(f"  Run: {run_name}")
    print(f"  LLM: {LLM_MODEL}, API: {API_BASE_URL}\n")

    # API health check
    async with httpx.AsyncClient(timeout=10.0) as check:
        try:
            resp = await check.get(f"{API_BASE_URL}/api/health")
            health = resp.json()
            status = health.get("status", "?")
            count = health.get("doc_count", 0)
            print(f"API: {status}, chunks: {count}, qdrant: {health.get('qdrant')}, ollama: {health.get('ollama')}\n")
        except Exception as exc:
            print(f"API unavailable ({API_BASE_URL}): {exc}")
            sys.exit(1)

    # generate ~60s + 2x judge ~15s per question
    http_client = httpx.AsyncClient(timeout=httpx.Timeout(300.0))
    results: list[dict] = []

    try:
        for i, entry in enumerate(dataset, 1):
            result = await evaluate_entry(http_client, entry, i, len(dataset))
            results.append(result)

            # write after every question so an interrupt does not lose the run
            results_file.parent.mkdir(parents=True, exist_ok=True)
            with open(results_file, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print()
    finally:
        await http_client.aclose()

    print(f"Results written to: {results_file}")
    print_summary_table(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate the RAG system")
    parser.add_argument("--run-name", required=True, help="Run name, e.g. run12_crossencoder")
    args = parser.parse_args()
    asyncio.run(main(args.run_name))
