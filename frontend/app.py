"""Streamlit UI for the DokuWiki RAG system."""

import json
import re
import time

import httpx
import streamlit as st
from dotenv import load_dotenv
import os

load_dotenv()

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
CHAT_URL = f"{API_BASE_URL}/api/chat"
STREAM_URL = f"{API_BASE_URL}/api/chat/stream"
HEALTH_URL = f"{API_BASE_URL}/api/health"
NAMESPACES_URL = f"{API_BASE_URL}/api/namespaces"

MAX_HISTORY_TURNS = int(os.getenv("MAX_HISTORY_TURNS", "10"))
OLLAMA_GENERATE_TIMEOUT = float(os.getenv("OLLAMA_GENERATE_TIMEOUT", "180"))

st.set_page_config(
    page_title="Wiki RAG",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.block-container { padding-top: 1rem; }

.source-card {
    border: 1px solid #e0e0e0;
    border-radius: 8px;
    padding: 10px 14px;
    margin-bottom: 8px;
    background: #fafafa;
}
.source-title {
    font-weight: 600;
    font-size: 0.9em;
    color: #1a73e8;
}
.source-section {
    font-size: 0.8em;
    color: #5f6368;
    margin-bottom: 4px;
}
.source-preview {
    font-size: 0.8em;
    color: #3c4043;
    line-height: 1.4;
}
.source-score {
    font-size: 0.75em;
    color: #9aa0a6;
    margin-top: 4px;
}

.latency-badge {
    display: inline-block;
    background: #f1f3f4;
    border-radius: 4px;
    padding: 2px 8px;
    font-size: 0.75em;
    color: #5f6368;
    margin-right: 6px;
}
</style>
""", unsafe_allow_html=True)


def _init_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "namespace_filter" not in st.session_state:
        st.session_state.namespace_filter = ""
    if "use_streaming" not in st.session_state:
        st.session_state.use_streaming = True
    if "namespaces" not in st.session_state:
        st.session_state.namespaces = []

_init_state()


def _fetch_namespaces() -> list[str]:
    try:
        resp = httpx.get(NAMESPACES_URL, timeout=10)
        if resp.status_code == 200:
            return resp.json().get("namespaces", [])
    except Exception:
        pass
    return []


# Sidebar

with st.sidebar:
    st.title("⚙️ Settings")

    health_placeholder = st.empty()
    try:
        resp = httpx.get(HEALTH_URL, timeout=5)
        h = resp.json()
        status_icon = "🟢" if h["status"] == "ok" else "🟡"
        doc_count = h.get("doc_count", 0)
        health_placeholder.markdown(
            f"{status_icon} **Status:** {h['status']}\n\n"
            f"- Qdrant: {'✅' if h['qdrant'] else '❌'}\n"
            f"- Ollama: {'✅' if h['ollama'] else '❌'}\n"
            f"- Reranker: {'✅' if h['reranker'] else '❌'}\n"
            f"- Chunks: **{doc_count}**"
        )
    except Exception:
        health_placeholder.error("❌ API unavailable")

    st.divider()

    if not st.session_state.namespaces:
        st.session_state.namespaces = _fetch_namespaces()

    ns_options = [""] + st.session_state.namespaces
    ns_labels = ["All namespaces"] + st.session_state.namespaces

    current_idx = 0
    if st.session_state.namespace_filter in ns_options:
        current_idx = ns_options.index(st.session_state.namespace_filter)

    selected_label = st.selectbox(
        "Wiki namespace",
        options=ns_labels,
        index=current_idx,
        help="Restrict the search to one namespace.",
    )
    st.session_state.namespace_filter = "" if selected_label == "All namespaces" else selected_label

    if st.button("🔄 Refresh namespaces", use_container_width=True):
        st.session_state.namespaces = _fetch_namespaces()
        st.rerun()

    st.session_state.use_streaming = st.toggle(
        "Stream the answer",
        value=st.session_state.use_streaming,
    )

    st.divider()

    if st.button("🗑️ Clear history", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption(f"API: `{API_BASE_URL}`")


st.title("📚 Wiki RAG")
st.caption("Ask questions about the corporate documentation. Answers link back to their sources.")


def _render_sources(sources: list[dict]) -> None:
    if not sources:
        return

    with st.expander(f"📎 Sources ({len(sources)})", expanded=True):
        for s in sources:
            rank = s.get("rank", "?")
            title = s.get("title", "")
            section = s.get("section", "")
            wiki_url = s.get("wiki_url", "#")
            preview = s.get("content_preview", "")
            score = s.get("score", 0)

            st.markdown(f"""
<div class="source-card">
  <div class="source-title">[{rank}] <a href="{wiki_url}" target="_blank">{title}</a></div>
  <div class="source-section">{section}</div>
  <div class="source-preview">{preview[:180]}{"..." if len(preview) > 180 else ""}</div>
  <div class="source-score">Score: {score:.4f}</div>
</div>
""", unsafe_allow_html=True)


def _render_latency(latency: dict[str, float]) -> None:
    if not latency:
        return
    total = sum(latency.values())
    badges = " ".join(
        f'<span class="latency-badge">{k}: {v:.2f}s</span>'
        for k, v in latency.items()
    )
    badges += f' <span class="latency-badge"><b>total: {total:.2f}s</b></span>'
    st.markdown(badges, unsafe_allow_html=True)


def _build_history() -> list[dict]:
    history = []
    msgs = st.session_state.messages[-MAX_HISTORY_TURNS * 2:]
    for msg in msgs:
        history.append({"role": msg["role"], "content": msg["content"]})
    return history


def _render_message(msg: dict) -> None:
    role = msg["role"]
    with st.chat_message(role):
        st.markdown(msg["content"])
        if role == "assistant":
            _render_sources(msg.get("sources", []))
            _render_latency(msg.get("latency", {}))


for msg in st.session_state.messages:
    _render_message(msg)


if prompt := st.chat_input("Ask a question about the documentation"):

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    payload = {
        "question": prompt,
        "history": _build_history()[:-1],
        "namespace_filter": st.session_state.namespace_filter or None,
    }

    with st.chat_message("assistant"):
        answer_placeholder = st.empty()
        sources: list[dict] = []
        latency: dict[str, float] = {}

        if st.session_state.use_streaming:
            accumulated = ""
            try:
                with httpx.stream(
                    "POST",
                    STREAM_URL,
                    json=payload,
                    timeout=httpx.Timeout(OLLAMA_GENERATE_TIMEOUT),
                ) as resp:
                    for line in resp.iter_lines():
                        if not line.startswith("data: "):
                            continue
                        raw = line[6:].strip()
                        try:
                            event = json.loads(raw)
                        except json.JSONDecodeError:
                            continue

                        etype = event.get("type")

                        if etype == "sources":
                            sources = event.get("data", [])
                            _render_sources(sources)

                        elif etype == "token":
                            token = event.get("data", "")
                            accumulated += token
                            answer_placeholder.markdown(accumulated + "▌")

                        elif etype == "done":
                            final = event.get("answer", accumulated)
                            sources = event.get("sources", sources)
                            answer_placeholder.markdown(final)

                        elif etype == "error":
                            answer_placeholder.error(f"Error: {event.get('data', 'Unknown error')}")
                            break

            except httpx.HTTPError as e:
                answer_placeholder.error(f"Could not reach the API: {e}")
                final = ""

            answer = final if "final" in dir() else accumulated

        else:
            answer_placeholder.markdown("⏳ *Working on it...*")
            try:
                resp = httpx.post(
                    CHAT_URL,
                    json=payload,
                    timeout=httpx.Timeout(OLLAMA_GENERATE_TIMEOUT),
                )
                resp.raise_for_status()
                data = resp.json()
                answer = data.get("answer", "")
                sources = data.get("sources", [])
                latency = data.get("latency", {})

                answer_placeholder.markdown(answer)
                _render_sources(sources)
                _render_latency(latency)

            except httpx.HTTPStatusError as e:
                err = e.response.json().get("detail", str(e))
                answer_placeholder.error(f"API error: {err}")
                answer = ""
            except httpx.HTTPError as e:
                answer_placeholder.error(f"Connection error: {e}")
                answer = ""

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
        "latency": latency,
    })
