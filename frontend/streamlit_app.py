import json
from datetime import datetime
from typing import Any, Dict, List

import requests
import plotly.io as pio
import streamlit as st

st.set_page_config(
    page_title="AI Data Analyst",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.stApp {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    min-height: 100vh;
}

.metric-card {
    background: rgba(255,255,255,0.07);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 12px;
    padding: 1.2rem;
    text-align: center;
    backdrop-filter: blur(10px);
}
.metric-card h3 { color: #a78bfa; font-size: 0.85rem; margin: 0 0 0.4rem; font-weight: 500; }
.metric-card p  { color: #f1f5f9; font-size: 1.6rem; font-weight: 700; margin: 0; }

.section-header {
    color: #c4b5fd;
    font-size: 1.1rem;
    font-weight: 600;
    padding: 0.5rem 0;
    border-bottom: 1px solid rgba(196,181,253,0.3);
    margin-bottom: 1rem;
}

.status-ok   { background:#10b981; color:#fff; padding:2px 10px; border-radius:999px; font-size:0.78rem; }
.status-warn { background:#f59e0b; color:#fff; padding:2px 10px; border-radius:999px; font-size:0.78rem; }

.chat-user {
    background: rgba(139,92,246,0.25);
    border-left: 3px solid #8b5cf6;
    border-radius: 8px;
    padding: 0.8rem 1rem;
    margin: 0.5rem 0;
}
.chat-assistant {
    background: rgba(255,255,255,0.05);
    border-left: 3px solid #06b6d4;
    border-radius: 8px;
    padding: 0.8rem 1rem;
    margin: 0.5rem 0;
}
.chat-user p, .chat-assistant p { color: #e2e8f0; margin: 0; }
.chat-label { font-size: 0.72rem; font-weight: 600; margin-bottom: 4px; }
.chat-user .chat-label      { color: #a78bfa; }
.chat-assistant .chat-label { color: #67e8f9; }

.insight-box {
    background: rgba(6,182,212,0.1);
    border: 1px solid rgba(6,182,212,0.3);
    border-radius: 10px;
    padding: 1.2rem;
    color: #e2e8f0;
    line-height: 1.7;
}

.stTabs [data-baseweb="tab-list"] { gap: 8px; }
.stTabs [data-baseweb="tab"] {
    background: rgba(255,255,255,0.05);
    border-radius: 8px 8px 0 0;
    color: #94a3b8;
    padding: 8px 20px;
    font-weight: 500;
}
.stTabs [aria-selected="true"] {
    background: rgba(139,92,246,0.3) !important;
    color: #c4b5fd !important;
}

[data-testid="stFileUploader"] {
    background: rgba(255,255,255,0.04);
    border: 2px dashed rgba(139,92,246,0.5);
    border-radius: 12px;
}

[data-testid="stSidebar"] { background: rgba(15,12,41,0.95) !important; }

.stButton > button {
    background: linear-gradient(135deg, #8b5cf6, #6366f1);
    color: white;
    border: none;
    border-radius: 8px;
    padding: 0.5rem 1.5rem;
    font-weight: 600;
    transition: opacity 0.2s;
}
.stButton > button:hover { opacity: 0.85; }
</style>
""", unsafe_allow_html=True)

import os
API_BASE = os.getenv("API_BASE_URL", "http://localhost:8000")

EXAMPLE_QUESTIONS = [
    "Which column has the strongest correlation?",
    "What are the key trends in this dataset?",
    "Are there any anomalies or outliers?",
    "Which category performs best?",
    "What is the average value of the numeric columns?",
    "Summarise this dataset in 3 bullet points.",
]


def init_session():
    defaults = {
        "dataset_id": None,
        "metadata": None,
        "analysis_result": None,
        "chat_history": [],
        "ollama_available": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_session()


def api_health() -> Dict[str, Any]:
    try:
        return requests.get(f"{API_BASE}/health", timeout=5).json()
    except Exception:
        return {"status": "unreachable", "ollama_available": False, "model": "-"}


def api_upload(file_bytes: bytes, filename: str) -> Dict[str, Any]:
    return requests.post(
        f"{API_BASE}/upload",
        files={"file": (filename, file_bytes, "text/csv")},
        timeout=30,
    ).json()


def api_analyze(dataset_id: str) -> Dict[str, Any]:
    return requests.post(
        f"{API_BASE}/analyze",
        json={"dataset_id": dataset_id},
        timeout=120,
    ).json()


def api_chat(dataset_id: str, question: str, history: List[Dict]) -> Dict[str, Any]:
    return requests.post(
        f"{API_BASE}/chat",
        json={"dataset_id": dataset_id, "question": question, "chat_history": history},
        timeout=60,
    ).json()


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📊 AI Data Analyst")
    st.markdown("*Powered by Ollama + LangGraph*")
    st.divider()

    st.markdown("### 🔌 System Status")
    health = api_health()
    ollama_ok = health.get("ollama_available", False)
    st.session_state.ollama_available = ollama_ok

    col1, col2 = st.columns(2)
    with col1:
        label = "API ✓" if health.get("status") == "healthy" else "API ⚠"
        cls = "status-ok" if health.get("status") == "healthy" else "status-warn"
        st.markdown(f'<span class="{cls}">{label}</span>', unsafe_allow_html=True)
    with col2:
        label = "Ollama ✓" if ollama_ok else "Ollama ✗"
        cls = "status-ok" if ollama_ok else "status-warn"
        st.markdown(f'<span class="{cls}">{label}</span>', unsafe_allow_html=True)

    if not ollama_ok:
        st.warning("⚠️ Start Ollama to enable AI insights.\n\n`ollama serve`")

    st.markdown(f"**Model:** `{health.get('model', 'mistral')}`")
    st.divider()

    st.markdown("### 💡 Example Questions")
    for q in EXAMPLE_QUESTIONS:
        st.markdown(f"- *{q}*")
    st.divider()

    if st.button("🗑️ Reset Session", use_container_width=True):
        for k in ["dataset_id", "metadata", "analysis_result", "chat_history"]:
            st.session_state[k] = None if k != "chat_history" else []
        st.rerun()

    st.markdown(
        "<div style='color:#475569;font-size:0.72rem;margin-top:1rem'>"
        "FastAPI · LangGraph · Ollama · Streamlit"
        "</div>",
        unsafe_allow_html=True,
    )


# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown(
    "<h1 style='color:#c4b5fd;font-size:2rem;font-weight:700;margin-bottom:0.2rem'>"
    "📊 AI Data Analyst</h1>"
    "<p style='color:#94a3b8;font-size:1rem;margin-top:0'>Upload a CSV → instant AI-powered "
    "analysis, visualisations, and insights.</p>",
    unsafe_allow_html=True,
)
st.divider()

tab_upload, tab_analysis, tab_charts, tab_chat = st.tabs([
    "📁 Upload", "📈 Analysis", "📉 Charts", "💬 Chat",
])


# ── Upload Tab ─────────────────────────────────────────────────────────────────
with tab_upload:
    st.markdown('<div class="section-header">Upload Your Dataset</div>', unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Drag & drop a CSV file or click to browse",
        type=["csv"],
        help="Supported: CSV files up to 50 MB",
    )

    if uploaded is not None:
        col_btn, _ = st.columns([1, 3])
        with col_btn:
            do_upload = st.button("⬆️ Upload & Preview", use_container_width=True)

        if do_upload:
            with st.spinner("Uploading and validating…"):
                resp = api_upload(uploaded.getvalue(), uploaded.name)

            if resp.get("success"):
                meta = resp["metadata"]
                st.session_state.dataset_id = meta["dataset_id"]
                st.session_state.metadata = meta
                st.session_state.analysis_result = None
                st.session_state.chat_history = []
                st.success(f"✅ **{meta['filename']}** uploaded successfully!")
            else:
                st.error(f"❌ Upload failed: {resp.get('message')}")

    if st.session_state.metadata:
        meta = st.session_state.metadata
        st.divider()
        st.markdown('<div class="section-header">Dataset Overview</div>', unsafe_allow_html=True)

        m1, m2, m3, m4 = st.columns(4)
        for col, label, value in [
            (m1, "Rows", f"{meta['rows']:,}"),
            (m2, "Columns", str(meta["columns"])),
            (m3, "File Size", f"{meta['file_size_kb']:.1f} KB"),
            (m4, "Uploaded", meta["upload_timestamp"][:10]),
        ]:
            with col:
                st.markdown(
                    f'<div class="metric-card"><h3>{label}</h3><p>{value}</p></div>',
                    unsafe_allow_html=True,
                )

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-header">Column Information</div>', unsafe_allow_html=True)
        st.dataframe(
            [
                {
                    "Column": c["name"], "Type": c["dtype"],
                    "Non-Null": c["non_null_count"], "Missing": c["null_count"],
                    "Missing %": f"{c['null_percentage']:.1f}%",
                }
                for c in meta["column_info"]
            ],
            use_container_width=True, hide_index=True,
        )


# ── Analysis Tab ───────────────────────────────────────────────────────────────
with tab_analysis:
    if not st.session_state.dataset_id:
        st.info("📁 Upload a dataset first.")
    else:
        st.markdown('<div class="section-header">AI-Powered Analysis</div>', unsafe_allow_html=True)

        run_col, _ = st.columns([1, 3])
        with run_col:
            run_btn = st.button("▶️ Run Analysis", use_container_width=True)

        if run_btn:
            with st.spinner("🔍 Running analysis pipeline…"):
                resp = api_analyze(st.session_state.dataset_id)
            if resp.get("success"):
                st.session_state.analysis_result = resp["result"]
            else:
                st.error(f"Analysis failed: {resp.get('message')}")

        if st.session_state.analysis_result:
            result = st.session_state.analysis_result

            t1, t2, t3, t4 = st.columns(4)
            for col, label, value in [
                (t1, "⏱️ Analysis", f"{result['analysis_time_seconds']:.2f}s"),
                (t2, "📉 Charts", f"{result['chart_time_seconds']:.2f}s"),
                (t3, "🤖 LLM", f"{result['llm_time_seconds']:.2f}s"),
                (t4, "🔌 Ollama", "✅ Online" if result["ollama_available"] else "⚠️ Offline"),
            ]:
                with col:
                    st.markdown(
                        f'<div class="metric-card"><h3>{label}</h3>'
                        f'<p style="font-size:1.2rem">{value}</p></div>',
                        unsafe_allow_html=True,
                    )

            st.markdown("<br>", unsafe_allow_html=True)

            if result["descriptive_stats"]:
                st.markdown('<div class="section-header">📊 Descriptive Statistics</div>', unsafe_allow_html=True)
                st.dataframe(result["descriptive_stats"], use_container_width=True, hide_index=True)

            if result["strong_correlations"]:
                st.markdown('<div class="section-header">🔗 Strong Correlations</div>', unsafe_allow_html=True)
                st.dataframe(result["strong_correlations"], use_container_width=True, hide_index=True)
            else:
                st.info("No strong correlations found (threshold: 0.7).")

            st.markdown('<div class="section-header">🤖 AI Insights</div>', unsafe_allow_html=True)
            if not result["ollama_available"]:
                st.warning("⚠️ Ollama offline — showing rule-based insights.")
            st.markdown(
                f'<div class="insight-box">{result["insights"]}</div>',
                unsafe_allow_html=True,
            )


# ── Charts Tab ─────────────────────────────────────────────────────────────────
with tab_charts:
    if not st.session_state.analysis_result:
        st.info("📈 Run analysis first (Analysis tab → Run Analysis).")
    else:
        result = st.session_state.analysis_result
        charts = result.get("charts", [])

        if not charts:
            st.warning("No charts were generated for this dataset.")
        else:
            st.markdown(
                f'<div class="section-header">📉 Visualisations ({len(charts)} charts)</div>',
                unsafe_allow_html=True,
            )
            for i in range(0, len(charts), 2):
                cols = st.columns(2)
                for j, col in enumerate(cols):
                    if i + j < len(charts):
                        chart = charts[i + j]
                        with col:
                            st.markdown(f"**{chart['title']}**")
                            try:
                                fig = pio.from_json(json.dumps(chart["plotly_json"]))
                                st.plotly_chart(fig, use_container_width=True)
                            except Exception as e:
                                st.error(f"Chart render error: {e}")


# ── Chat Tab ───────────────────────────────────────────────────────────────────
with tab_chat:
    if not st.session_state.dataset_id:
        st.info("📁 Upload a dataset first, then ask questions here.")
    else:
        st.markdown('<div class="section-header">💬 Ask About Your Data</div>', unsafe_allow_html=True)

        if not st.session_state.ollama_available:
            st.warning("⚠️ Ollama offline. Start it with `ollama serve` to enable Q&A.")

        history = st.session_state.chat_history
        if history:
            st.markdown("**Conversation History**")
            for msg in history:
                if msg["role"] == "user":
                    st.markdown(
                        f'<div class="chat-user">'
                        f'<div class="chat-label">🧑 You</div>'
                        f'<p>{msg["content"]}</p></div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f'<div class="chat-assistant">'
                        f'<div class="chat-label">🤖 Assistant</div>'
                        f'<p>{msg["content"]}</p></div>',
                        unsafe_allow_html=True,
                    )
            st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("**Quick questions:**")
        q_cols = st.columns(3)
        for idx, q in enumerate(EXAMPLE_QUESTIONS[:3]):
            with q_cols[idx]:
                if st.button(q, key=f"quick_q_{idx}", use_container_width=True):
                    st.session_state["prefill_question"] = q

        prefill = st.session_state.pop("prefill_question", "")
        question = st.text_input(
            "Ask a question about your dataset:",
            value=prefill,
            placeholder="e.g. Which column has the strongest correlation?",
        )

        send_col, clear_col = st.columns([1, 1])
        with send_col:
            send_btn = st.button("📤 Send", use_container_width=True, disabled=not question)
        with clear_col:
            if st.button("🗑️ Clear History", use_container_width=True):
                st.session_state.chat_history = []
                st.rerun()

        if send_btn and question:
            user_msg = {"role": "user", "content": question, "timestamp": datetime.now().isoformat()}
            st.session_state.chat_history.append(user_msg)

            with st.spinner("🤖 Thinking…"):
                resp = api_chat(
                    st.session_state.dataset_id,
                    question,
                    st.session_state.chat_history[:-1],
                )

            if resp.get("success"):
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": resp["answer"],
                    "timestamp": datetime.now().isoformat(),
                })
                if resp.get("llm_time_seconds", 0) > 0:
                    st.caption(f"⏱️ {resp['llm_time_seconds']:.2f}s")
            else:
                st.error("Failed to get a response. Please try again.")

            st.rerun()
