"""
chat_ui.py — Streamlit Frontend (Editorial Private-Banking Theme)
-----------------------------------------------------------------
Connects to the FastAPI RAG backend and displays grounded answers
with aligned citations and retrieved evidence provenance.
"""

import html
import os
import requests
import streamlit as st


# ============================================================
# PAGE SETUP (must be first Streamlit call)
# ============================================================
st.set_page_config(
    page_title="RBC Banking Desk — Verified FAQ Assistant",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# BACKEND URL RESOLUTION
# ============================================================
def load_backend_url() -> str:
    try:
        url = st.secrets.get("RAG_BACKEND_URL")
    except Exception:
        url = None
    return url or os.getenv("RAG_BACKEND_URL", "http://localhost:8000")


BACKEND_URL = load_backend_url().rstrip("/")


# ============================================================
# LOAD CSS
# ============================================================
CSS_PATH = os.path.join(os.path.dirname(__file__), "static", "style.css")


def load_css(path: str):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


load_css(CSS_PATH)


# ============================================================
# SESSION STATE
# ============================================================
if "messages" not in st.session_state:
    st.session_state["messages"] = []  # list of dicts: {role, text, citations, confidence}

if "retrieved_docs" not in st.session_state:
    st.session_state["retrieved_docs"] = []

if "pending_prompt" not in st.session_state:
    st.session_state["pending_prompt"] = None


# ============================================================
# HERO HEADER
# ============================================================
st.markdown(
    """
    <div class="hero">
        <div class="hero-eyebrow">Verified FAQ Knowledge Base</div>
        <h1>RBC Banking Support Desk</h1>
        <p>
            Ask everyday banking questions about cards, fraud protection, payments, and accounts.
            Every response is grounded strictly in official FAQ excerpts with traceable citations.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# ANSWER RENDERER
# ============================================================
def render_answer_block(text: str, citations: list, confidence: float = 0.0):
    """Render structured literal answers cleanly with brass citation pills."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    short_ans = None
    detail_bullets = []
    other_lines = []

    section = None
    for ln in lines:
        if ln.startswith("Short Answer:"):
            short_ans = ln.replace("Short Answer:", "", 1).strip()
            section = "short"
        elif ln == "Details:":
            section = "details"
        elif ln in {"Important Notes:", "Sources:"}:
            section = "skip"
        elif section == "details":
            detail_bullets.append(ln.lstrip("•- ").strip())
        elif section != "skip":
            other_lines.append(ln)

    if short_ans:
        safe_short = html.escape(short_ans)
        st.markdown(
            f"""
            <div class="short-answer-box">
                <div class="short-answer-label">Summary</div>
                {safe_short}
            </div>
            """,
            unsafe_allow_html=True,
        )

    if detail_bullets:
        for bullet in detail_bullets:
            st.markdown(f"- {bullet}")
    elif not short_ans:
        st.markdown(text)

    if citations or confidence > 0:
        pills_html = "".join(
            f'<span class="citation-pill">CIT:{cid}</span>' for cid in citations
        )
        conf_html = (
            f'<span class="confidence-pill">Match {int(min(1.0, max(0.0, confidence)) * 100)}%</span>'
            if confidence > 0
            else ""
        )
        st.markdown(
            f'<div class="citation-row">{pills_html}{conf_html}</div>',
            unsafe_allow_html=True,
        )


def query_backend(prompt: str):
    """Send query to FastAPI /ask and append response to session history."""
    st.session_state["messages"].append(
        {"role": "user", "text": prompt, "citations": [], "confidence": 0.0}
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        placeholder.markdown(
            "<span class='typing'>Searching verified FAQ records...</span>",
            unsafe_allow_html=True,
        )

        try:
            response = requests.get(
                f"{BACKEND_URL}/ask",
                params={"query": prompt, "top_k": 5},
                timeout=50,
            )
            response.raise_for_status()
            data = response.json()

            answer = data.get("answer", "No answer returned.")
            retrieved_docs = data.get("retrieved", [])
            citations_used = data.get("citations_used", [])
            confidence = float(data.get("confidence", 0.0))
        except Exception as e:
            answer = f"Could not reach the RAG backend at `{BACKEND_URL}`.\n\nDetails: `{e}`"
            retrieved_docs = []
            citations_used = []
            confidence = 0.0

        placeholder.empty()
        render_answer_block(answer, citations_used, confidence)

    st.session_state["messages"].append(
        {
            "role": "assistant",
            "text": answer,
            "citations": citations_used,
            "confidence": confidence,
        }
    )
    st.session_state["retrieved_docs"] = retrieved_docs


# ============================================================
# QUICK-START PROMPTS (shown when conversation is empty)
# ============================================================
SUGGESTED_QUESTIONS = [
    "How do I report a lost or stolen credit card?",
    "How do I report a fraudulent transaction?",
    "How do I activate my new RBC credit card?",
    "How do I set up automatic payments for my card?",
]

if not st.session_state["messages"]:
    st.markdown('<div class="prompt-label">Try asking</div>', unsafe_allow_html=True)
    cols = st.columns(2)
    for idx, q in enumerate(SUGGESTED_QUESTIONS):
        if cols[idx % 2].button(q, key=f"suggest_{idx}", use_container_width=True):
            st.session_state["pending_prompt"] = q
            st.rerun()


# ============================================================
# RENDER CHAT HISTORY
# ============================================================
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            render_answer_block(
                msg["text"],
                msg.get("citations", []),
                msg.get("confidence", 0.0),
            )
        else:
            st.markdown(msg["text"])


# ============================================================
# HANDLE USER INPUT (typed or quick-start click)
# ============================================================
typed_prompt = st.chat_input("Ask a banking question (e.g., lost card, fraud, activation)...")
active_prompt = typed_prompt or st.session_state.pop("pending_prompt", None)

if active_prompt:
    query_backend(active_prompt)


# ============================================================
# SIDEBAR — RETRIEVED EVIDENCE
# ============================================================
with st.sidebar:
    st.markdown(
        '<div class="sidebar-section-title">Retrieved Evidence</div>'
        '<div class="sidebar-subtitle">Official FAQ excerpts supporting the latest answer.</div>',
        unsafe_allow_html=True,
    )

    if st.session_state["messages"]:
        if st.button("Clear conversation", use_container_width=True):
            st.session_state["messages"] = []
            st.session_state["retrieved_docs"] = []
            st.rerun()
        st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

    retrieved = st.session_state["retrieved_docs"]

    if retrieved:
        for doc in retrieved:
            question = html.escape(str(doc.get("question", "FAQ Excerpt")))
            chunk = html.escape(str(doc.get("chunk", "")))
            if len(chunk) > 280:
                chunk = chunk[:280].rsplit(" ", 1)[0] + "…"

            cit_id = doc.get("citation_id", "?")
            topic = html.escape(str(doc.get("topic", "general")))
            final_score = float(doc.get("final_score", doc.get("score", 0.0)))
            bar_width = min(100, max(5, int(final_score * 100)))
            url = doc.get("url")
            link_html = (
                f'<a href="{html.escape(url)}" target="_blank">View source ↗</a>'
                if url
                else ""
            )

            st.markdown(
                f"""
                <div class="evidence-card">
                    <div class="evidence-header">
                        <span class="evidence-cit">CIT:{cit_id}</span>
                        <span class="evidence-topic">{topic}</span>
                    </div>
                    <div class="evidence-question">{question}</div>
                    <div class="evidence-chunk">{chunk}</div>
                    <div class="score-track">
                        <div class="score-bar" style="width:{bar_width}%;"></div>
                    </div>
                    <div class="evidence-footer">
                        <span>Relevance: {final_score:.2f}</span>
                        {link_html}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.info("Ask a question to inspect the exact FAQ sources and relevance scores.")

    with st.expander("Raw retrieval JSON"):
        st.json(retrieved)
