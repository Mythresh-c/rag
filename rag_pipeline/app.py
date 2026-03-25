"""
app.py — Streamlit UI for the Enterprise Knowledge Worker RAG Pipeline

Sections:
    Sidebar  — PDF upload, LLM / strategy / template selectors
    Tab 1    — Chat interface with message history
    Tab 2    — Documents overview and ChromaDB stats
    Tab 3    — Cross-strategy evaluation with charts
    Tab 4    — About page (architecture + tech stack)

Run with:
    streamlit run app.py
"""

import time
import requests
import streamlit as st
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
API_BASE = "http://localhost:8000"

# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Enterprise Knowledge Worker",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS — dark professional theme with blue accents
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    /* ---- Global overrides ---- */
    .stApp {
        background-color: #0e1117;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #161b22;
        border-right: 1px solid #21262d;
    }

    /* Header accent bar */
    .main-header {
        background: linear-gradient(90deg, #1f6feb 0%, #58a6ff 100%);
        padding: 1.2rem 1.5rem;
        border-radius: 10px;
        margin-bottom: 1.5rem;
    }
    .main-header h1 {
        color: white;
        margin: 0;
        font-size: 1.75rem;
        font-weight: 700;
    }
    .main-header p {
        color: #c9d1d9;
        margin: 0.25rem 0 0 0;
        font-size: 0.95rem;
    }

    /* Metric cards */
    .metric-card {
        background: #161b22;
        border: 1px solid #21262d;
        border-radius: 8px;
        padding: 1rem 1.25rem;
        text-align: center;
    }
    .metric-card h3 {
        color: #58a6ff;
        font-size: 2rem;
        margin: 0;
    }
    .metric-card p {
        color: #8b949e;
        margin: 0.25rem 0 0 0;
        font-size: 0.85rem;
    }

    /* Chat message bubbles */
    .chat-user {
        background: #1f6feb;
        color: white;
        padding: 0.75rem 1rem;
        border-radius: 12px 12px 4px 12px;
        margin: 0.5rem 0;
        max-width: 80%;
        margin-left: auto;
    }
    .chat-assistant {
        background: #21262d;
        color: #c9d1d9;
        padding: 0.75rem 1rem;
        border-radius: 12px 12px 12px 4px;
        margin: 0.5rem 0;
        max-width: 80%;
    }

    /* Source chunk expander */
    .source-chunk {
        background: #0d1117;
        border-left: 3px solid #1f6feb;
        padding: 0.6rem 0.8rem;
        margin: 0.4rem 0;
        border-radius: 0 6px 6px 0;
        font-size: 0.82rem;
        color: #8b949e;
    }

    /* Status badge */
    .status-badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .badge-success { background: #238636; color: white; }
    .badge-error   { background: #da3633; color: white; }
    .badge-warning { background: #d29922; color: white; }

    /* Hide default Streamlit footer */
    footer { visibility: hidden; }

    /* Tab label styling */
    .stTabs [data-baseweb="tab-list"] button {
        font-size: 1rem;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Helper — safely talk to the FastAPI backend
# ---------------------------------------------------------------------------
def api_get(endpoint: str, **kwargs):
    """GET request to the FastAPI backend with error handling."""
    try:
        resp = requests.get(f"{API_BASE}{endpoint}", timeout=30, **kwargs)
        resp.raise_for_status()
        return resp.json()
    except requests.ConnectionError:
        st.error("Cannot reach the FastAPI backend. Is it running on port 8000?")
        return None
    except Exception as exc:
        st.error(f"API error: {exc}")
        return None


def api_post(endpoint: str, **kwargs):
    """POST request to the FastAPI backend with error handling."""
    try:
        resp = requests.post(f"{API_BASE}{endpoint}", timeout=600, **kwargs)
        resp.raise_for_status()
        return resp.json()
    except requests.ConnectionError:
        st.error("Cannot reach the FastAPI backend. Is it running on port 8000?")
        return None
    except requests.HTTPError as exc:
        detail = ""
        try:
            detail = exc.response.json().get("detail", str(exc))
        except Exception:
            detail = str(exc)
        st.error(f"API error: {detail}")
        return None
    except Exception as exc:
        st.error(f"Request failed: {exc}")
        return None


def api_delete(endpoint: str, **kwargs):
    """DELETE request to the FastAPI backend."""
    try:
        resp = requests.delete(f"{API_BASE}{endpoint}", timeout=30, **kwargs)
        resp.raise_for_status()
        return resp.json()
    except requests.ConnectionError:
        st.error("Cannot reach the FastAPI backend. Is it running on port 8000?")
        return None
    except Exception as exc:
        st.error(f"API error: {exc}")
        return None


# ---------------------------------------------------------------------------
# Session state defaults
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "eval_results" not in st.session_state:
    st.session_state.eval_results = None


# ===========================================================================
# SIDEBAR
# ===========================================================================
with st.sidebar:
    st.markdown("## Enterprise Knowledge Worker")
    st.caption("AI-Powered Document Intelligence")
    st.divider()

    # ---- PDF Upload ----
    st.markdown("### Upload Documents")
    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        help="Upload a PDF document to add to the knowledge base.",
    )
    if uploaded_file is not None:
        with st.spinner("Processing document..."):
            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
            result = api_post("/upload", files=files)
        if result and result.get("status") == "success":
            st.success(f"Processed **{result['filename']}** — {result['chunks']} chunks created.")
        elif result:
            st.error(result.get("message", "Upload failed."))

    st.divider()

    # ---- LLM Provider ----
    st.markdown("### LLM Provider")
    llm_provider = st.selectbox(
        "Select LLM",
        options=["auto", "groq", "ollama"],
        index=0,
        help="Auto: Groq first, Ollama fallback. Groq: cloud only. Ollama: local only.",
    )

    # ---- Retrieval Strategy ----
    st.markdown("### Retrieval Strategy")
    strategy = st.selectbox(
        "Select strategy",
        options=["similarity", "mmr", "hybrid"],
        index=0,
        format_func=lambda x: {
            "similarity": "Similarity Search",
            "mmr": "MMR (Maximal Marginal Relevance)",
            "hybrid": "Hybrid (BM25 + Semantic)",
        }[x],
    )

    # ---- Prompt Template ----
    st.markdown("### Prompt Template")
    template = st.selectbox(
        "Select template",
        options=["basic", "detailed", "bullet"],
        index=0,
        format_func=lambda x: {
            "basic": "Basic Q&A",
            "detailed": "Detailed Analysis",
            "bullet": "Bullet Points",
        }[x],
    )

    st.divider()

    # ---- Quick health check ----
    if st.button("Check System Health", use_container_width=True):
        health = api_get("/health")
        if health:
            groq_ok = health["llm_backends"]["groq"]["available"]
            ollama_ok = health["llm_backends"]["ollama"]["available"]
            chunks = health["vectorstore"]["total_chunks"]
            st.markdown(
                f"**Groq:** {'Available' if groq_ok else 'Unavailable'}  \n"
                f"**Ollama:** {'Available' if ollama_ok else 'Unavailable'}  \n"
                f"**Chunks in store:** {chunks}"
            )

    # ---- Reset ----
    st.divider()
    if st.button("Reset Knowledge Base", type="secondary", use_container_width=True):
        result = api_delete("/reset")
        if result and result.get("status") == "success":
            st.success("Knowledge base cleared.")
            st.session_state.messages = []
        elif result:
            st.error(result.get("message", "Reset failed."))


# ===========================================================================
# MAIN AREA
# ===========================================================================

# ---- Header ----
st.markdown("""
<div class="main-header">
    <h1>Enterprise Knowledge Worker</h1>
    <p>AI-powered document analysis with multi-strategy retrieval and LLM failover</p>
</div>
""", unsafe_allow_html=True)

# ---- Tabs ----
tab_chat, tab_docs, tab_eval, tab_about = st.tabs([
    "Chat", "Documents", "Evaluate", "About",
])

# ===========================================================================
# TAB 1 — Chat
# ===========================================================================
with tab_chat:
    # Display message history
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.markdown(f'<div class="chat-user">{msg["content"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="chat-assistant">{msg["content"]}</div>', unsafe_allow_html=True)

            # Show metadata if available
            if "meta" in msg:
                meta = msg["meta"]
                cols = st.columns(4)
                cols[0].caption(f"LLM: {meta.get('llm_used', 'N/A')}")
                cols[1].caption(f"Model: {meta.get('model', 'N/A')}")
                cols[2].caption(f"Strategy: {meta.get('strategy', 'N/A')}")
                cols[3].caption(f"Chunks: {meta.get('chunks_used', 0)}")

                # Expandable source chunks
                if meta.get("source_chunks"):
                    with st.expander("View Retrieved Chunks", expanded=False):
                        for i, chunk in enumerate(meta["source_chunks"]):
                            st.markdown(
                                f'<div class="source-chunk">'
                                f'<strong>Chunk {i+1}</strong> — '
                                f'{chunk.get("source_file", "?")} (p.{chunk.get("page_number", "?")})<br/>'
                                f'{chunk.get("content", "")}'
                                f'</div>',
                                unsafe_allow_html=True,
                            )

    # Chat input
    user_question = st.chat_input("Ask a question about your documents...")
    if user_question:
        # Append user message
        st.session_state.messages.append({"role": "user", "content": user_question})
        st.markdown(f'<div class="chat-user">{user_question}</div>', unsafe_allow_html=True)

        # Call the API
        with st.spinner("Thinking..."):
            payload = {
                "question": user_question,
                "strategy": strategy,
                "template": template,
                "llm_provider": llm_provider,
            }
            result = api_post("/query", json=payload)

        if result:
            answer = result.get("answer", "No answer received.")
            meta = {
                "llm_used": result.get("llm_used", "unknown"),
                "model": result.get("model", "unknown"),
                "strategy": result.get("strategy", strategy),
                "chunks_used": result.get("chunks_used", 0),
                "source_chunks": result.get("source_chunks", []),
                "failover": result.get("failover"),
            }
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "meta": meta,
            })
            # Re-run to display the new message properly
            st.rerun()


# ===========================================================================
# TAB 2 — Documents
# ===========================================================================
with tab_docs:
    st.markdown("### Knowledge Base Overview")

    stats = api_get("/stats")
    if stats:
        # Top-level metrics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(
                f'<div class="metric-card"><h3>{stats["total_chunks"]}</h3>'
                f'<p>Total Chunks</p></div>',
                unsafe_allow_html=True,
            )
        with col2:
            st.markdown(
                f'<div class="metric-card"><h3>{stats["total_documents"]}</h3>'
                f'<p>Documents</p></div>',
                unsafe_allow_html=True,
            )
        with col3:
            st.markdown(
                f'<div class="metric-card"><h3>{stats["chunk_size"]}</h3>'
                f'<p>Chunk Size</p></div>',
                unsafe_allow_html=True,
            )

        st.divider()

        # Per-document breakdown
        doc_details = api_get("/documents")
        if doc_details:
            st.markdown("### Uploaded Documents")
            df = pd.DataFrame(doc_details)
            if not df.empty:
                st.dataframe(
                    df.rename(columns={"filename": "Document", "chunks": "Chunks"}),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("No documents uploaded yet. Use the sidebar to upload a PDF.")

        # Collection info
        st.divider()
        st.markdown("### Collection Details")
        col_a, col_b = st.columns(2)
        col_a.metric("Embedding Model", stats.get("embedding_model", "N/A"))
        col_b.metric("Chunk Overlap", stats.get("chunk_overlap", "N/A"))


# ===========================================================================
# TAB 3 — Evaluate
# ===========================================================================
with tab_eval:
    st.markdown("### Cross-Strategy Evaluation")
    st.caption(
        "Runs the same 10 questions through all three retrieval strategies "
        "and scores each on relevance and completeness."
    )

    if st.button("Run Evaluation", type="primary", use_container_width=True):
        with st.spinner("Running evaluation across all strategies (this may take a moment)..."):
            eval_data = api_post("/evaluate", params={"llm_provider": llm_provider})
        if eval_data:
            st.session_state.eval_results = eval_data

    results = st.session_state.eval_results
    if results:
        # Summary metrics
        st.divider()
        best = results.get("best_strategy", "N/A")
        improvement = results.get("improvement_pct", 0)

        col1, col2 = st.columns(2)
        col1.metric("Best Strategy", best.upper())
        col2.metric("Improvement over Worst", f"{improvement}%")

        # Summary table
        st.markdown("### Strategy Comparison")
        summary = results.get("summary", {})
        summary_rows = []
        for strat, scores in summary.items():
            summary_rows.append({
                "Strategy": strat.upper(),
                "Avg Relevance": scores["avg_relevance"],
                "Avg Completeness": scores["avg_completeness"],
                "Avg Combined": scores["avg_combined"],
            })
        df_summary = pd.DataFrame(summary_rows)
        st.dataframe(df_summary, use_container_width=True, hide_index=True)

        # Bar chart
        st.markdown("### Performance Chart")
        chart_df = df_summary.set_index("Strategy")[["Avg Relevance", "Avg Completeness", "Avg Combined"]]
        st.bar_chart(chart_df)

        # Detailed results table
        st.divider()
        st.markdown("### Detailed Results")
        detail_rows = []
        for r in results.get("results", []):
            detail_rows.append({
                "Question": r["question"][:60] + "..." if len(r["question"]) > 60 else r["question"],
                "Strategy": r["strategy"].upper(),
                "Relevance": r["relevance_score"],
                "Completeness": r["completeness_score"],
                "Combined": r["combined_score"],
                "Latency (s)": r["latency_seconds"],
                "LLM": r["llm_used"],
            })
        df_detail = pd.DataFrame(detail_rows)
        st.dataframe(df_detail, use_container_width=True, hide_index=True)
    else:
        st.info("Upload documents and click **Run Evaluation** to compare retrieval strategies.")


# ===========================================================================
# TAB 4 — About
# ===========================================================================
with tab_about:
    st.markdown("### How This Project Works")
    st.markdown("""
    This is a **Retrieval-Augmented Generation (RAG)** pipeline that lets you
    upload PDF documents, ask questions about their content, and get accurate,
    context-grounded answers.

    **How RAG works:**
    1. **Ingest** — PDFs are loaded, split into overlapping chunks, and each
       chunk is converted into a numerical vector (embedding).
    2. **Store** — The embeddings are saved in ChromaDB, a high-performance
       vector database that runs entirely on your machine.
    3. **Retrieve** — When you ask a question, the system finds the most
       relevant chunks using one of three strategies.
    4. **Generate** — The retrieved chunks are passed as context to a large
       language model, which generates a grounded answer.
    """)

    st.divider()
    st.markdown("### Retrieval Strategies")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**Similarity Search**")
        st.caption("Pure cosine similarity — fast and straightforward.")
    with col2:
        st.markdown("**MMR**")
        st.caption("Maximal Marginal Relevance — balances relevance with diversity.")
    with col3:
        st.markdown("**Hybrid**")
        st.caption("BM25 keyword search + semantic search fused together.")

    st.divider()
    st.markdown("### Tech Stack")
    tech = {
        "Component": [
            "Backend API", "RAG Framework", "Vector Store", "Embeddings",
            "Primary LLM", "Backup LLM", "Frontend", "PDF Processing",
        ],
        "Technology": [
            "FastAPI + Uvicorn", "LangChain", "ChromaDB (local)",
            "HuggingFace all-MiniLM-L6-v2", "Groq (llama-3.3-70b-versatile)",
            "Ollama + Qwen 2.5 Coder", "Streamlit", "PyPDF",
        ],
    }
    st.dataframe(pd.DataFrame(tech), use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("### Architecture")
    st.code("""
    +------------------+       +------------------+       +------------------+
    |   Streamlit UI   | ----> |   FastAPI API    | ----> |   LangChain      |
    |   (app.py)       |       |   (main.py)      |       |   RAG Pipeline   |
    +------------------+       +------------------+       +------------------+
                                      |                          |
                                      v                          v
                               +-------------+          +-----------------+
                               | ChromaDB    |          | Groq / Ollama   |
                               | (vectors)   |          | (LLM backends)  |
                               +-------------+          +-----------------+
    """, language=None)
