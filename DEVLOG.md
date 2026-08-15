# RAG Wiki development log

Project chronology grouped by phase. Reconstructed from git history, Claude Code session notes and configuration files.

---

## Phase 1 — Infrastructure

**Up to 2026-03-06** (folded into the first `v1.0` commit)

- Base stack up: Docker Compose, Python 3.12, FastAPI (async).
- Services deployed: Ollama v0.17.5, Qdrant v1.15.2, Streamlit UI.
- Volumes wired: `qdrant_data` (index), `ollama_data` (~6.4 GB of models), `./wiki-data` (bind mount, read-only).
- Models chosen: LLM `qwen2.5:7b` (later replaced), embeddings `bge-m3` (1024d).
- **Flash attention bug:** Ollama v0.13.5+ produced NaNs in bge-m3 embeddings. Pinned `OLLAMA_FLASH_ATTENTION=false` in `docker-compose.yml` (ollama issue #13572).

---

## Phase 2 — DokuWiki parser

**Up to 2026-03-06** (folded into `v1.0`)

- Parser for DokuWiki `.txt` files: FAQ-shaped pages, Russian plus technical English.
- Handling of inverted headings, `====== H1 ======` down to `== H5 ==`.
- Links `[[ns:page|Text]]` keep their display text; media `{{...}}` is dropped.
- Tables extracted as separate chunks.
- Tests: 65.
- Result: 445 documents → ~1,785 chunks (1,745 text, 40 table), averaging 207 tokens per chunk.

---

## Phase 3 — Indexer

**Up to 2026-03-06** (folded into `v1.0`)

- Chunking: `CHUNK_SIZE=512`, `CHUNK_OVERLAP_PCT=0.15`.
- Hybrid vectors: dense (bge-m3, 1024d) plus sparse (Python-side TF hash, `SPARSE_VOCAB_SIZE=30000`).
- Tokenisation regex `[а-яёa-z]{2,}` kept in sync between `indexer.py` and `retriever.py`.
- Qdrant applies IDF on the query side (`modifier: "idf"`).
- Collection `wiki_chunks`, recreated on every indexing run.
- Tests: 38.

---

## Phase 4 — API

**Up to 2026-03-06** (folded into `v1.0`)

- FastAPI service with streamed responses.
- Endpoints: `GET /api/health`, `POST /api/chat`, `POST /api/chat/stream`, `POST /api/search`, `GET /api/namespaces`.
- Pipeline: `embed → hybrid search (RRF top-50) → cosine threshold → rerank (top-8) → generate (with [N] citations) → post-process [N] into wiki links`.
- Reranker behind an `async rerank(...)` interface: `NoneReranker` (production default, 0 ms), `LLMReranker` (Qwen scoring 0–10, ~25–30 s), `CrossEncoderReranker` (bge-reranker-v2-m3, ~50–60 s on CPU).

---

## Phase 5 — Streamlit UI

**Up to 2026-03-06** (folded into `v1.0`)

- Main chat page on Streamlit (`http://localhost:8501/`).
- Streaming support, citation rendering and links back to wiki pages.

---

## Phase 7 — Quality evaluation

Dataset: 34 Q&A pairs. Ten runs across different configurations.

### 2026-03-06 — initial v1.0
- **Run 1 (baseline):** Hit@10 71%, Citation 56%, Relevancy 7.6, Faithfulness 6.0.

### 2026-03-08 — similarity threshold added
- Introduced a cosine similarity threshold on the dense top-1 result (`retriever.dense_top1_score()`), checked BEFORE reranking and generation — saves 40–90 s on irrelevant queries.
- Measured gap: irrelevant ~0.38–0.41, relevant ~0.68, so a 0.45 threshold is safe.
- **Run 2** (`SIMILARITY_THRESHOLD=0.45`): Hit 65%, Cite 59%, Rel 7.9, Faith 6.3.
- **Run 3** (`RERANK_TOP_N=8`): Hit 65%, Cite 47%, Rel 7.9, Faith 6.3.
- **Run 4 — dataset fix** (12 ambiguous questions corrected): Hit **85%**, Cite **68%** — the single largest jump (+20pp / +21pp).
- **Run 5** (cross-encoder reranker): Hit 82%, Cite 71%. Better quality, but ~50 s of CPU latency — unusable in production.

### 2026-03-09 — qwen3, contextual retrieval, dataset improvements
- Enabled **contextual retrieval** (LLM context added to the embedding only, `CONTEXT_MODEL=qwen3:8b`).
- Moved to **qwen3:8b** (5.2 GB, fits the 6 GB VRAM of a GTX 1660 Ti). qwen3.5:4b is too small (faith −3.0); qwen3.5:9b does not fit in VRAM.
- `LLM_DISABLE_THINKING=true` for qwen3.
- **Run 6** (contextual retrieval): Hit **97%**, Cite **76%**.
- **Run 7** (strict prompt — REJECTED): Cite fell to 59%, Faith 5.6. Conclusion: "stop and think" beats "ABSOLUTELY FORBIDDEN" on 7B-class models.
- **Run 8** (balanced prompt): Cite **79%**, Faith 6.9.
- **Run 9 — current best:** qwen3:8b + contextual + balanced prompt → **Hit 97% / Cite 76% / Rel 7.7 / Faith 7.9**. All four metrics green for the first time.
- **Run 10** (qwen3.5:4b — REJECTED): Faith 4.9.

### What actually drove the improvement (Run 1 → Run 9)
1. Dataset fix: +20pp hit, +21pp cite.
2. Contextual retrieval: +12pp hit, +8pp cite.
3. qwen3:8b: +1.0 faith, +0.7 rel.
4. Balanced prompt: +0.8 faith.
5. Cross-encoder: +3pp cite (offline only).
6. Similarity threshold 0.45: blocks off-topic hallucinations.

---

## Post-eval refactoring and stabilisation

### 2026-03-18 — parameters moved into .env
- Most parameters lifted out of the code into `.env`.
- `.env` is gitignored, `.env.example` is committed — the two have to be kept in sync.

### 2026-03-18 — hardcoded values removed from scripts
- Hardcoded values stripped out of the utility scripts.

### 2026-03-20 — indexer bug fixes, DokuWiki example
- Indexer bug fixes; a DokuWiki example page added.

### 2026-03-25
- Small fixes, not described precisely in the history.

### 2026-03-26
- Verified: 35 distinct namespaces in Qdrant (`завод:сервисы:mes:...`).

### 2026-03-31 — bug fixes, hardcode fixes, path fixes
- A series of path fixes and remaining hardcoded values.
- Historical bug fixes from this period, reconstructed from architecture notes:
  - `retriever.py`: `query=dense_vec` → `query=dense_vector` (parameter name).
  - `config.py`: relative `.env` path → absolute, for Docker compatibility.
  - `pipeline.py`: the threshold checked `rrf_score` instead of `rerank_score`.
  - `main.py`: `create_reranker` was handed `llm_model` instead of `reranker_model`.
  - `reranker.py`: `create_reranker` was missing the cross-encoder branch.

---

## Indexing control from the UI

### 2026-04-06 — frontend touch-ups, cleanup, README
- Minor frontend changes, stray comments removed.
- Added **README.md** at the project root: a detailed step-by-step for installation and usage.

### 2026-04-15 — indexing controls added to the frontend as a new page
- New Streamlit page `frontend/pages/indexing.py` — configuration, launch, status and logs for indexing.
- Backend through the **Docker SDK** (`docker==7.1.0`) — the API drives the `rag-indexer` container.
- The Docker socket is mounted into `rag-api` (`/var/run/docker.sock`).
- New environment variables: `INDEXER_IMAGE`, `DOCKER_NETWORK`.
- New endpoints: `POST /api/indexing/start`, `GET /api/indexing/status`, `POST /api/indexing/stop`, `POST /api/indexing/cleanup`.
- Approach: wrap the existing container through the Docker SDK rather than rewrite the indexer.
- Status: WIP.

---

## State as of 2026-04-15

- **All phases (1 infra, 2 parser, 3 indexer, 4 API, 5 UI, 7 eval) are DONE.**
- **Best configuration — Run 9:** qwen3:8b + bge-m3 + contextual retrieval + balanced prompt + `SIMILARITY_THRESHOLD=0.45` + `RERANKER_TYPE=none`.
- **Metrics:** Hit@10 97% / Citation 76% / Relevancy 7.7 / Faithfulness 7.9.
- **Latency (NoneReranker, local):** embed ~0.16 s, retrieve ~0.06 s, cosine ~5 ms, generate ~18–90 s (median ~28 s).
- **Indexing:** ~3.5 h with contextualisation, ~8 min without.
- In progress: the indexing control UI.
