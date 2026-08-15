# RAG Wiki — architecture and engineering decisions

Built for an industrial plant. This repository holds the code and the architecture; the customer's wiki content has been replaced with a synthetic corpus (see `tests/fixtures/`). The metrics below were measured on the customer's closed corpus.

## Overview

**Name:** RAG Wiki — intelligent search over a corporate DokuWiki.

**In one line:** a web application that answers free-form questions from corporate wiki content and cites its sources. The audience is staff working with the documentation of a manufacturing MES system.

**The user problem:** searching DokuWiki requires knowing exact page names and namespaces. People burn time walking the section tree, fail to find relevant material, or work from outdated pages. The system replaces manual search with a dialogue: you ask in natural language (Russian or English) and get a coherent answer with direct links to the source pages.

## Technical architecture

### Stack

| Layer | Technology |
|---|---|
| Backend (API) | Python 3.12, FastAPI (async), Pydantic, httpx |
| Frontend | Streamlit (multipage) |
| LLM runtime | Ollama v0.17.5 |
| LLM (generation) | `qwen3:8b` (5.2 GB, GTX 1660 Ti, 6 GB VRAM) |
| Embeddings | `bge-m3` (1024d dense + TF-hash sparse) |
| Vector DB | Qdrant v1.15.2 (hybrid dense+sparse search via RRF) |
| Content source | DokuWiki (flat `.txt` files) |
| Orchestration | Docker Compose (profiles `app`, `indexer`) |
| Indexing control | Docker SDK for Python |

### Component interaction

```
Browser ──> Streamlit (8501) ──HTTP──> FastAPI (8000)
                                          │
                                          ├──> Ollama (11434)   [embed, generate]
                                          ├──> Qdrant (6333)    [hybrid search]
                                          └──> Docker SDK ──> Indexer container
                                                                  │
                                                                  └──> wiki-data/ (DokuWiki .txt)
```

Every component is a separate container on one Docker network. Ollama and Qdrant are long-running services with health checks; `indexer` is started on demand through the Docker SDK, directly from the API.

### Key architectural decisions

1. **Hybrid search (dense + sparse) fused with RRF** instead of pure vector search — the sparse vector catches rare terms such as part numbers and report codes, which a dense model dissolves into general semantics.
2. **Contextual retrieval** — before a chunk is embedded, the LLM writes a short context blurb (one or two sentences on where the chunk sits in the document) and it is prepended to the text. Worth +12pp Hit@10.
3. **Cosine similarity threshold (0.45) applied before rerank and generation** — rejects irrelevant questions and saves 40–90 seconds of LLM generation on off-topic queries.
4. **Pluggable reranker (none / llm / cross-encoder)** behind a single interface — made it cheap to compare the options in offline evaluation; production runs `none` because of latency.
5. **Streaming over SSE** — the user sees the source list immediately and the answer token by token, which cuts perceived response time.
6. **Indexing controlled through the Docker SDK** — the API talks to the host Docker socket and orchestrates the `indexer` container (start/stop/status/logs) instead of the indexer being rewritten as an in-process Python task.

### Repository layout

```
dokuwiki-rag/
├── api/                FastAPI backend
│   ├── routers/        HTTP endpoints (chat.py, indexing.py)
│   ├── services/       pipeline, embedder, retriever, reranker, generator, indexing
│   ├── models/         Pydantic schemas
│   ├── config.py
│   └── main.py         lifespan, DI singletons
├── indexer/            Indexing pipeline (parser, chunker, contextualizer, indexer)
├── frontend/           Streamlit UI
│   ├── app.py          main chat
│   └── pages/indexing.py   indexing control
├── prompts/            Text templates for the LLM
├── tests/              unit tests (parser, chunker), fixtures and eval harness
│   ├── fixtures/       synthetic DokuWiki corpus the tests run on
│   └── eval/           evaluation scripts (the Q&A dataset itself is not published)
├── scripts/            init scripts and smoke tests
├── wiki-data/          DokuWiki content (.txt, bind mount, not in git)
├── docker-compose.yml
└── .env.example
```

## Implemented functionality

### Working in the final version

- **Chat interface** with conversation history (up to 10 message pairs fed to the LLM as context).
- **Hybrid search** (dense + sparse, RRF, top-50 narrowed to top-8 after reranking).
- **Source citation** — every fact in an answer carries a `[N]` marker that the post-processor turns into a clickable markdown link to the specific wiki page.
- **Wiki namespace filter** in the sidebar (35 namespaces).
- **Token streaming** with source cards shown up front.
- **Cosine similarity threshold** — fail-fast on irrelevant questions, returning "not found" instead of a hallucination.
- **Pluggable reranker** — three implementations (`none`, `llm`, `cross-encoder`) behind one interface.
- **Contextual retrieval** — LLM enrichment of chunks before embedding.
- **Indexing control from the UI** — a dedicated Streamlit page: parameter setup, launching the indexer container, status, logs, stop and cleanup.
- **9 HTTP endpoints:** `GET /api/health`, `POST /api/chat`, `POST /api/chat/stream`, `POST /api/search`, `GET /api/namespaces`, `POST /api/indexing/start`, `GET /api/indexing/status`, `POST /api/indexing/stop`, `POST /api/indexing/cleanup`.
- **Evaluation harness** — 34 questions in the dataset, 4 metrics (Retrieval Hit@10, Citation Accuracy, Answer Relevancy, Faithfulness), automated through `evaluate_rag.py`.

### Out of scope

- Authentication and access control.
- Incremental indexing — only a full collection rebuild.
- Production-grade monitoring (Prometheus / Grafana).
- The cross-encoder reranker is disabled in production: roughly 50 s of CPU latency for +3pp Citation does not pay for itself.

## Work plan and phases

Chronology by commit; the active period ran 2026-03-06 to 2026-04-15, about six weeks.

| Phase | Period | Content |
|---|---|---|
| **1: Infrastructure** | to 2026-03-06 | Docker Compose, Ollama + Qdrant, health checks, `.env` |
| **2: Parser** | to 2026-03-06 | DokuWiki markup → text and metadata, 65 unit tests |
| **3: Indexer** | to 2026-03-06 | chunker (512 tokens, 15% overlap), embedding, upsert into Qdrant, 38 unit tests |
| **4: API** | to 2026-03-06 | FastAPI, pipeline, retriever, reranker, generator, `/chat` |
| **5: UI** | to 2026-03-06 | Streamlit, chat, sources, namespace filter, streaming |
| **6: Quality tuning** | 2026-03-08 — 2026-03-09 | similarity threshold, move to qwen3:8b, contextual retrieval, dataset cleanup — **the metrics breakthrough (Run 9)** |
| **7: Eval framework** | 2026-03-09, in parallel | 34 Q&A pairs, 4 metrics, 16 evaluation runs |
| **8: Refactoring** | 2026-03-18 — 2026-03-25 | parameters moved into `.env`, hardcoded values removed from scripts, path fixes |
| **9: Bug fixes** | 2026-03-20 — 2026-03-31 | indexer bugs, DokuWiki example data, path fixes |
| **10: Documentation and UX** | 2026-04-06 | README, frontend polish |
| **11: Indexing control** | 2026-04-15 | Docker SDK, `/api/indexing/*`, Streamlit page |

## Engineering problems

### 1. Ollama flash attention breaks bge-m3 embeddings

**Problem.** After an Ollama upgrade (v0.13.5+), `bge-m3` started returning vectors with NaN components. Search returned garbage while the logs stayed clean — the bug only showed up as degraded metrics.

**Fix.** Narrowed it down by comparing embedding lengths and checking for NaNs. Flash attention in Ollama turned out to be incompatible with the bge-m3 architecture (ollama issue #13572). Forced `OLLAMA_FLASH_ATTENTION=false` on the `ollama` service in `docker-compose.yml`.

**What I took from it.** Environment reproducibility matters more than code correctness — the bug was upstream, but it surfaced in my system. Since then I pin the working version of an infrastructure container and read dependency changelogs before upgrading.

### 2. Low Hit@10 and Citation Accuracy at the start

**Problem.** Run 1 gave Hit@10 71%, Citation 56% — one question in three failed to surface the right document in the top 10. The instinct was to reach for a different reranker or model.

**Fix.** Manual review of all 34 questions showed that 12 of them were ambiguous or simply wrong in the dataset itself (Run 4: +20pp Hit). Contextual retrieval came next — the LLM adds a short context description to each chunk before embedding (Run 6: +12pp Hit). Together: 71% → 97%.

**What I took from it.** "Improve the model" is the last step, not the first. Clean the data and the pre-processing, then add architecture, and only then change the model. Every change gets its own run against the same dataset, otherwise you cannot tell what actually helped.

### 3. Keeping the sparse vector synchronised between indexer and retriever

**Problem.** The sparse vector is a Python-side TF hash, not part of the Ollama API. Tokenisation at index time and at query time has to be **bit-for-bit** identical, or the same word lands in different buckets and sparse search degenerates into noise.

**Fix.** Pinned a shared regex `[а-яёa-z]{2,}` and the algorithm `abs(hash(token)) % SPARSE_VOCAB_SIZE` across `indexer/indexer.py` and `api/services/retriever.py`. Vocabulary size lives in `.env` (`SPARSE_VOCAB_SIZE=30000`); changing it forces a reindex.

**What I took from it.** Any structure built outside the database and then compared inside it needs a contract — the parameters belong in one place (`.env`), and the implementation needs an explicit warning comment.

### 4. The cosine threshold has to be computed separately from the RRF score

**Problem.** The first version of the threshold filtered on `rrf_score`. But RRF is **rank-based**: the top-1 result gives roughly 0.016 almost regardless of how good the match actually is. Relevant and irrelevant questions scored the same.

**Fix.** Added a dedicated `retriever.dense_top1_score()` — one extra Qdrant query on the dense vector alone with `limit=1`, returning the raw cosine similarity. Measured across the dataset: irrelevant questions land at 0.38–0.41, relevant ones at 0.68. A 0.45 threshold sits comfortably in the gap.

**What I took from it.** Scores from different algorithms are not comparable; you have to know what each number actually measures. The extra 5 ms per threshold query buys back 40–90 seconds of LLM generation on irrelevant questions.

### 5. qwen3 thinks out loud and eats the token budget

**Problem.** After the move to qwen3:8b, answers came back with long `<think>…</think>` blocks inside the content — the model spent half of `num_predict=1024` on reasoning and the user-facing answer got truncated.

**Fix.** Defence in depth: the Ollama payload carries `"think": False` (qwen3's native flag), and `_postprocess_citations` keeps a regex fallback that strips `<think>…</think>` from the answer anyway.

**What I took from it.** Model flags in production need defensive code behind them — a vendor can ship an update that changes a flag's default. Test the shape of the answer, not only its content.

## Results and metrics

### Numbers

- **Final metrics (Run 9, 2026-03-09):** Hit@10 **97%**, Citation Accuracy **76%**, Answer Relevancy **7.7/10**, Faithfulness **7.9/10** — the first run with all four metrics in the green at once.
- **Index size:** 445 documents → 1,785 chunks (1,745 text, 40 table), mean chunk length 207 tokens, 35 distinct wiki namespaces.
- **Latency (production, NoneReranker):** embed 0.16 s + retrieve 0.06 s + cosine check 0.005 s + generate 18–90 s (median 28 s).
- **Endpoints:** 9 HTTP REST (5 for chat and search, 4 for indexing control).
- **Codebase:** roughly 6,000 lines of Python, excluding `wiki-data` and third-party test suites.
- **Tests:** 65 parser unit tests + 38 indexer unit tests; all 103 run against the synthetic corpus in `tests/fixtures/` without Docker. The 34-question eval dataset was built from the customer's closed corpus and is not published here.
- **Evaluation runs:** 16 experiments across models, rerankers, prompts and contextual retrieval.
- **Active development:** about six weeks, 2026-03-06 to 2026-04-15; dated chronology in [DEVLOG.md](DEVLOG.md). This repository was published as a single commit — the original one contained customer data and stayed private.

### How it differed from the original plan

| Originally planned | What shipped |
|---|---|
| qwen2.5:7b | qwen3:8b (faithfulness +1.0) |
| Pure vector search | Hybrid (dense + sparse RRF) plus contextual retrieval |
| Cross-encoder reranker in production | NoneReranker in production (CE too slow); CE kept for offline evaluation |
| A single `/chat` endpoint | 9 endpoints, including indexing control through the Docker SDK |
| Indexing launched from the CLI | An operator UI page with configuration and logs |
| "One metrics run will do" | A full eval framework with 16 controlled runs |

## Annotated excerpts

### Excerpt 1: hybrid search with RRF fusion in a single Qdrant query

One `query_points` call wraps two independent searches (dense and sparse) and their fusion through Reciprocal Rank Fusion. Qdrant does this atomically, with no network round-trip in between.

```python
result = await self._client.query_points(
    collection_name="wiki_chunks",
    prefetch=[
        Prefetch(query=dense_vector, using="dense",  limit=50, filter=ns_filter),
        Prefetch(query=sparse_vec,   using="sparse", limit=50, filter=ns_filter),
    ],
    query=FusionQuery(fusion=Fusion.RRF),
    limit=50,
    with_payload=True,
)
```

**Why this is not trivial:** RRF is rank-based, not score-based. A document ranked 1st by dense and 5th by sparse scores `1/(60+1) + 1/(60+5) = 0.0318`. That rewards documents both algorithms agree on and damps the outliers of either one.

### Excerpt 2: failing fast on cosine similarity before the LLM

Generation costs 18–90 seconds. One extra 5 ms Qdrant query rejects irrelevant questions before any GPU time is spent.

```python
if self._similarity_threshold > 0:                            # 0.45
    best_cosine = await self._retriever.dense_top1_score(
        dense_vector=dense_vec,
        namespace_filter=request.namespace_filter,
    )
    if best_cosine < self._similarity_threshold:
        return ChatResponse(
            answer=self._no_answer_message,
            sources=[],
            latency=latency,
        )
```

**Why this is not trivial:** the check uses the cosine from a dense-only query rather than the RRF score from the main search. RRF returns nearly identical values for top-1 regardless of match quality, so filtering on it is useless. Measurements put relevant questions around 0.68 and irrelevant ones around 0.40 — a gap of roughly 0.27, which makes a 0.45 threshold robust to noise.
