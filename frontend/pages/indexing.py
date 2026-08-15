"""Streamlit UI - indexing control."""

import os
import time

import httpx
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
HEALTH_URL = f"{API_BASE_URL}/api/health"
INDEXING_START_URL = f"{API_BASE_URL}/api/indexing/start"
INDEXING_STATUS_URL = f"{API_BASE_URL}/api/indexing/status"
INDEXING_STOP_URL = f"{API_BASE_URL}/api/indexing/stop"
INDEXING_CLEANUP_URL = f"{API_BASE_URL}/api/indexing/cleanup"

st.set_page_config(
    page_title="Indexing",
    page_icon="🔄",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
.block-container { padding-top: 1rem; }
</style>
""",
    unsafe_allow_html=True,
)


def _fetch_status() -> dict | None:
    try:
        resp = httpx.get(INDEXING_STATUS_URL, timeout=10)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        pass
    return None


def _start_indexing(params: dict) -> dict:
    try:
        resp = httpx.post(INDEXING_START_URL, json=params, timeout=15)
        return resp.json()
    except Exception as e:
        return {"ok": False, "error": str(e)}


def _stop_indexing() -> dict:
    try:
        resp = httpx.post(INDEXING_STOP_URL, timeout=15)
        return resp.json()
    except Exception as e:
        return {"ok": False, "error": str(e)}


def _cleanup() -> None:
    try:
        httpx.post(INDEXING_CLEANUP_URL, timeout=10)
    except Exception:
        pass


STATE_LABELS = {
    "idle": "⚪ Idle",
    "running": "🟢 Running",
    "finished": "🔵 Finished",
    "error": "🔴 Error",
}


# ── Sidebar ──

with st.sidebar:
    st.title("⚙️ Indexing")

    try:
        resp = httpx.get(HEALTH_URL, timeout=5)
        h = resp.json()
        status_icon = "🟢" if h["status"] == "ok" else "🟡"
        st.markdown(
            f"{status_icon} **Status:** {h['status']}\n\n"
            f"- Qdrant: {'✅' if h['qdrant'] else '❌'}\n"
            f"- Ollama: {'✅' if h['ollama'] else '❌'}\n"
            f"- Chunks: **{h.get('doc_count', 0)}**"
        )
    except Exception:
        st.error("❌ API unavailable")

    st.divider()

    status = _fetch_status()
    if status is None:
        st.markdown("**Indexing:** —")
    else:
        st.markdown(f"**Indexing:** {STATE_LABELS.get(status.get('state', 'idle'), status.get('state', ''))}")

    st.divider()
    st.caption(f"API: `{API_BASE_URL}`")


# ── Main ──

st.title("🔄 Indexing")
st.caption("Index the wiki documents into Qdrant.")

if status is None:
    st.error("API unavailable")
    st.stop()

state = status.get("state", "idle")
running = status.get("running", False)
progress = status.get("progress", {}) or {}

if running:
    st.markdown("**Indexing in progress…**")

    stage = progress.get("stage", "")
    stage_display = {
        "parsing": "Parsing documents",
        "chunking": "Chunking",
        "contextualizing": "Contextualisation",
        "indexing": "Indexing into Qdrant",
    }.get(stage, stage)
    if stage_display:
        st.caption(f"Stage: {stage_display}")

    ctx_done = progress.get("ctx_done")
    ctx_total = progress.get("ctx_total")
    if ctx_done is not None and ctx_total:
        pct = ctx_done / max(ctx_total, 1)
        st.progress(pct, text=f"Contextualisation: {ctx_done}/{ctx_total}")

    if st.button("⏹️ Stop", type="secondary"):
        result = _stop_indexing()
        if result.get("ok"):
            st.success("Stopped")
            time.sleep(1)
            st.rerun()
        else:
            st.error(result.get("error", "Error"))

    time.sleep(3)
    st.rerun()

elif state == "finished":
    chunks = progress.get("chunks_indexed", 0)
    if chunks:
        st.success(f"Done: **{chunks}** chunks indexed")
    else:
        st.success("Indexing finished")

    use_context = st.toggle(
        "Contextualisation (LLM)",
        value=True,
        help="Writes an LLM context blurb for every chunk. Improves retrieval, but takes ~30 min on the full corpus.",
        key="finished_use_context",
    )
    doc_limit = st.number_input(
        "Document limit",
        min_value=0,
        value=0,
        help="0 = all documents",
        key="finished_doc_limit",
    )

    if st.button("🚀 New indexing run", type="primary"):
        _cleanup()
        result = _start_indexing({"use_context": use_context, "doc_limit": int(doc_limit)})
        if result.get("ok"):
            st.success("Indexing started")
            time.sleep(1)
            st.rerun()
        else:
            st.error(f"Could not start: {result.get('error', 'Unknown error')}")

elif state == "error":
    st.error("Indexing failed")
    logs = status.get("logs", [])
    if logs:
        with st.expander("Last log lines", expanded=True):
            st.code("\n".join(logs[-30:]), language=None)

    if st.button("Reset", type="primary"):
        _cleanup()
        st.rerun()

else:
    use_context = st.toggle(
        "Contextualisation (LLM)",
        value=True,
        help="Writes an LLM context blurb for every chunk. Improves retrieval, but takes ~30 min on the full corpus.",
    )
    doc_limit = st.number_input(
        "Document limit",
        min_value=0,
        value=0,
        help="0 = all documents",
    )

    if st.button("🚀 Start", type="primary"):
        result = _start_indexing({"use_context": use_context, "doc_limit": int(doc_limit)})
        if result.get("ok"):
            st.success("Indexing started")
            time.sleep(1)
            st.rerun()
        else:
            st.error(f"Could not start: {result.get('error', 'Unknown error')}")
