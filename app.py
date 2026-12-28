import html
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from src.rag import ConversationalRAGPipeline

FAVICON_PATH = Path(__file__).parent / "assets" / "favicon.png"

st.set_page_config(
    page_title="Conversational RAG",
    page_icon=str(FAVICON_PATH) if FAVICON_PATH.exists() else None,
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    :root {
        color-scheme: light !important;
        --bg-canvas: #F6F1E9;
        --bg-sidebar: #EBE4D8;
        --bg-card: #FCF9F4;
        --bg-soft-grey: #E2DBD0;
        --border-main: #D2C9BA;
        --border-strong: #C2B8A7;
        --ink-main: #23272B;
        --ink-muted: #525A62;
        --orange-main: #C86C3D;
        --orange-hover: #B15C31;
        --orange-soft: #F5E6DC;
        --orange-border: #E3BEA8;
        --orange-ink: #823E1B;
        --blue-main: #3E6B89;
        --blue-soft: #E5EEF3;
        --blue-border: #B3C7D5;
        --blue-ink: #22455C;
        --yellow-main: #C4931E;
        --yellow-soft: #FBF2D7;
        --yellow-border: #E4CE8A;
        --yellow-ink: #5E4307;
    }

    html,
    body,
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    [data-testid="stMainBlockContainer"] {
        background-color: var(--bg-canvas) !important;
        color: var(--ink-main) !important;
        color-scheme: light !important;
    }

    [data-testid="stHeader"],
    [data-testid="stToolbar"],
    [data-testid="stBottom"],
    [data-testid="stBottom"] > div,
    [data-testid="stBottomBlockContainer"] {
        background-color: var(--bg-canvas) !important;
        color: var(--ink-main) !important;
    }

    [data-testid="stHeader"] button,
    [data-testid="stHeader"] svg,
    [data-testid="stToolbar"] button,
    [data-testid="stToolbar"] svg,
    [data-testid="collapsedControl"] svg,
    [data-testid="stSidebarCollapseButton"] svg {
        color: var(--ink-main) !important;
        fill: var(--ink-main) !important;
    }

    .block-container {
        max-width: 960px;
        padding-top: 1.75rem;
        padding-bottom: 3rem;
    }

    [data-testid="stSidebar"],
    [data-testid="stSidebar"] > div:first-child,
    [data-testid="stSidebarContent"] {
        background-color: var(--bg-sidebar) !important;
        border-right: 1px solid var(--border-main) !important;
        color: var(--ink-main) !important;
    }

    [data-testid="stSidebar"] .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2rem;
    }

    .stApp [data-testid="stMarkdownContainer"] p,
    .stApp [data-testid="stMarkdownContainer"] li,
    .stApp [data-testid="stMarkdownContainer"] span,
    .stApp [data-testid="stMarkdownContainer"] strong,
    .stApp [data-testid="stMarkdownContainer"] em,
    .stApp [data-testid="stMarkdownContainer"] h1,
    .stApp [data-testid="stMarkdownContainer"] h2,
    .stApp [data-testid="stMarkdownContainer"] h3,
    .stApp [data-testid="stMarkdownContainer"] h4,
    [data-testid="stSidebar"] label,
    [data-testid="stWidgetLabel"] p {
        color: var(--ink-main) !important;
    }

    .stApp [data-testid="stCaptionContainer"],
    .stApp [data-testid="stCaptionContainer"] p,
    .stApp [data-testid="stCaptionContainer"] span {
        color: var(--ink-muted) !important;
    }

    .stApp [data-testid="stMarkdownContainer"] code {
        background-color: var(--bg-soft-grey) !important;
        color: var(--ink-main) !important;
        border: 1px solid var(--border-main) !important;
        border-radius: 4px;
        padding: 0.1rem 0.35rem;
    }

    .stApp [data-testid="stCodeBlock"] pre,
    .stApp [data-testid="stCodeBlock"] code {
        background-color: #EFEAE0 !important;
        color: var(--ink-main) !important;
    }

    .stApp hr,
    [data-testid="stSidebar"] hr {
        border-color: var(--border-main) !important;
    }

    [data-testid="stFileUploader"] section,
    [data-testid="stFileUploaderDropzone"] {
        background-color: var(--bg-card) !important;
        border: 1px dashed var(--border-strong) !important;
        border-radius: 8px !important;
        color: var(--ink-main) !important;
    }

    [data-testid="stFileUploaderDropzone"] span,
    [data-testid="stFileUploaderDropzone"] small,
    [data-testid="stFileUploaderDropzone"] p,
    [data-testid="stFileUploaderDropzone"] div,
    [data-testid="stFileUploaderDropzoneInstructions"] span,
    [data-testid="stFileUploaderDropzoneInstructions"] small {
        color: var(--ink-muted) !important;
    }

    [data-testid="stFileUploaderDropzone"] svg {
        color: var(--blue-main) !important;
        fill: var(--blue-main) !important;
    }

    [data-testid="stFileUploaderFile"] {
        background-color: var(--bg-card) !important;
        border: 1px solid var(--border-main) !important;
        border-radius: 6px !important;
        padding: 0.35rem 0.5rem !important;
    }

    [data-testid="stFileUploaderFileName"],
    [data-testid="stFileUploaderFile"] div,
    [data-testid="stFileUploaderFile"] span {
        color: var(--ink-main) !important;
    }

    [data-testid="stFileUploaderFile"] small {
        color: var(--ink-muted) !important;
    }

    [data-testid="stFileUploaderFile"] svg {
        color: var(--ink-muted) !important;
        fill: var(--ink-muted) !important;
    }

    [data-testid="stChatMessage"] {
        background-color: var(--bg-card) !important;
        border: 1px solid var(--border-main) !important;
        border-radius: 8px !important;
        padding: 0.9rem 1rem !important;
        margin-bottom: 0.75rem !important;
        color: var(--ink-main) !important;
    }

    [data-testid="stChatInput"],
    [data-testid="stChatInput"] > div {
        background-color: var(--bg-card) !important;
        border: 1px solid var(--border-strong) !important;
        border-radius: 8px !important;
        color: var(--ink-main) !important;
    }

    [data-testid="stChatInput"] > div:focus-within {
        border-color: var(--blue-main) !important;
        box-shadow: 0 0 0 1px var(--blue-main) !important;
    }

    [data-testid="stChatInput"] textarea,
    [data-testid="stChatInput"] input {
        background-color: transparent !important;
        color: var(--ink-main) !important;
        caret-color: var(--orange-main) !important;
    }

    [data-testid="stChatInput"] textarea::placeholder,
    [data-testid="stChatInput"] input::placeholder {
        color: var(--ink-muted) !important;
        opacity: 1 !important;
    }

    [data-testid="stChatInputSubmitButton"] {
        background-color: var(--orange-main) !important;
        border-radius: 6px !important;
        color: var(--bg-card) !important;
    }

    [data-testid="stChatInputSubmitButton"]:disabled {
        background-color: var(--bg-soft-grey) !important;
        color: var(--ink-muted) !important;
    }

    [data-testid="stChatInputSubmitButton"] svg {
        color: var(--bg-card) !important;
        fill: var(--bg-card) !important;
    }

    [data-testid="stChatInputSubmitButton"]:disabled svg {
        color: var(--ink-muted) !important;
        fill: var(--ink-muted) !important;
    }

    [data-testid="stExpander"] details,
    [data-testid="stExpander"] {
        background-color: var(--bg-canvas) !important;
        border: 1px solid var(--border-main) !important;
        border-radius: 6px !important;
    }

    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary span,
    [data-testid="stExpander"] summary p {
        color: var(--blue-ink) !important;
        background-color: var(--blue-soft) !important;
    }

    [data-testid="stExpander"] summary {
        border-radius: 6px !important;
    }

    [data-testid="stExpander"] summary svg {
        color: var(--blue-main) !important;
        fill: var(--blue-main) !important;
    }

    [data-testid="stAlert"] {
        border-radius: 6px !important;
        border: 1px solid var(--border-main) !important;
    }

    [data-testid="stAlert"] p,
    [data-testid="stAlert"] span,
    [data-testid="stAlert"] div {
        color: var(--ink-main) !important;
    }

    [data-testid="stSpinner"] p,
    [data-testid="stSpinner"] span {
        color: var(--ink-muted) !important;
    }

    .stButton > button,
    [data-testid="stFileUploaderDropzone"] button {
        border-radius: 6px !important;
        font-weight: 500 !important;
        background-color: var(--bg-card) !important;
        border: 1px solid var(--border-strong) !important;
        color: var(--ink-main) !important;
    }

    .stButton > button p,
    .stButton > button span,
    [data-testid="stFileUploaderDropzone"] button span {
        color: var(--ink-main) !important;
    }

    .stButton > button:hover,
    [data-testid="stFileUploaderDropzone"] button:hover {
        background-color: var(--blue-soft) !important;
        border-color: var(--blue-main) !important;
        color: var(--blue-ink) !important;
    }

    .stButton > button:hover p,
    .stButton > button:hover span,
    [data-testid="stFileUploaderDropzone"] button:hover span {
        color: var(--blue-ink) !important;
    }

    .stButton > button[kind="primary"],
    .stButton > button[data-testid="stBaseButton-primary"],
    .stButton > button[data-testid="baseButton-primary"] {
        background-color: var(--orange-main) !important;
        border: 1px solid var(--orange-hover) !important;
        color: var(--bg-card) !important;
    }

    .stButton > button[kind="primary"] p,
    .stButton > button[kind="primary"] span,
    .stButton > button[data-testid="stBaseButton-primary"] p,
    .stButton > button[data-testid="stBaseButton-primary"] span,
    .stButton > button[data-testid="baseButton-primary"] p,
    .stButton > button[data-testid="baseButton-primary"] span {
        color: var(--bg-card) !important;
    }

    .stButton > button[kind="primary"]:hover,
    .stButton > button[data-testid="stBaseButton-primary"]:hover,
    .stButton > button[data-testid="baseButton-primary"]:hover {
        background-color: var(--orange-hover) !important;
        border-color: var(--orange-hover) !important;
        color: var(--bg-card) !important;
    }

    .stButton > button[kind="primary"]:hover p,
    .stButton > button[kind="primary"]:hover span,
    .stButton > button[data-testid="stBaseButton-primary"]:hover p,
    .stButton > button[data-testid="stBaseButton-primary"]:hover span,
    .stButton > button[data-testid="baseButton-primary"]:hover p,
    .stButton > button[data-testid="baseButton-primary"]:hover span {
        color: var(--bg-card) !important;
    }

    .stButton > button:disabled,
    .stButton > button[disabled],
    .stButton > button[kind="primary"]:disabled,
    .stButton > button[data-testid="stBaseButton-primary"]:disabled,
    .stButton > button[data-testid="baseButton-primary"]:disabled {
        background-color: var(--bg-soft-grey) !important;
        border: 1px solid var(--border-main) !important;
        color: var(--ink-muted) !important;
        opacity: 1 !important;
    }

    .stButton > button:disabled p,
    .stButton > button:disabled span,
    .stButton > button[disabled] p,
    .stButton > button[disabled] span,
    .stButton > button[kind="primary"]:disabled p,
    .stButton > button[kind="primary"]:disabled span,
    .stButton > button[data-testid="stBaseButton-primary"]:disabled p,
    .stButton > button[data-testid="stBaseButton-primary"]:disabled span,
    .stButton > button[data-testid="baseButton-primary"]:disabled p,
    .stButton > button[data-testid="baseButton-primary"]:disabled span {
        color: var(--ink-muted) !important;
    }

    .rag-header {
        display: flex;
        align-items: flex-start;
        justify-content: space-between;
        gap: 1rem;
        padding-bottom: 1rem;
        margin-bottom: 1.25rem;
        border-bottom: 1px solid var(--border-main);
    }

    .rag-title-wrap {
        border-left: 4px solid var(--orange-main);
        padding-left: 0.85rem;
    }

    .stApp .rag-title {
        margin: 0 !important;
        font-size: 1.6rem !important;
        font-weight: 700 !important;
        color: var(--ink-main) !important;
        letter-spacing: -0.02em;
        line-height: 1.2;
    }

    .stApp .rag-subtitle {
        margin: 0.35rem 0 0 0 !important;
        font-size: 0.92rem !important;
        color: var(--ink-muted) !important;
        line-height: 1.45;
    }

    .rag-status-group {
        display: flex;
        align-items: center;
        gap: 0.45rem;
        flex-shrink: 0;
        padding-top: 0.25rem;
    }

    .stApp .rag-badge {
        display: inline-block;
        padding: 0.28rem 0.65rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        white-space: nowrap;
        border: 1px solid var(--border-strong);
        background-color: var(--bg-soft-grey);
        color: var(--ink-main) !important;
    }

    .stApp .rag-badge-pending {
        background-color: var(--yellow-soft);
        border-color: var(--yellow-border);
        color: var(--yellow-ink) !important;
    }

    .stApp .rag-badge-ready {
        background-color: var(--blue-soft);
        border-color: var(--blue-border);
        color: var(--blue-ink) !important;
    }

    .stApp .rag-section-label {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: var(--ink-muted) !important;
        margin: 0.25rem 0 0.5rem 0;
    }

    .stApp .rag-queue-note {
        margin: 0.45rem 0 0.55rem 0;
        padding: 0.38rem 0.6rem;
        border-radius: 6px;
        background-color: var(--blue-soft);
        border: 1px solid var(--blue-border);
        color: var(--blue-ink) !important;
        font-size: 0.78rem;
        font-weight: 600;
    }

    .rag-file-list {
        margin: 0.65rem 0 0.25rem 0;
        padding: 0;
        list-style: none;
    }

    .rag-file-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 0.5rem;
        padding: 0.45rem 0.65rem;
        margin-bottom: 0.35rem;
        background-color: var(--bg-card);
        border: 1px solid var(--border-main);
        border-left: 3px solid var(--blue-main);
        border-radius: 6px;
        font-size: 0.82rem;
    }

    .stApp .rag-file-name {
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
        font-weight: 500;
        color: var(--ink-main) !important;
    }

    .stApp .rag-file-size {
        color: var(--ink-muted) !important;
        font-size: 0.75rem;
        white-space: nowrap;
    }

    .rag-stat-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 0.5rem;
        margin: 0.5rem 0 0.75rem 0;
    }

    .rag-stat-box {
        background-color: var(--bg-card);
        border: 1px solid var(--border-main);
        border-radius: 6px;
        padding: 0.55rem 0.7rem;
    }

    .stApp .rag-stat-value {
        font-size: 1.05rem;
        font-weight: 700;
        color: var(--ink-main) !important;
        line-height: 1.2;
    }

    .stApp .rag-stat-label {
        font-size: 0.72rem;
        color: var(--ink-muted) !important;
        margin-top: 0.15rem;
    }

    .rag-summary-box {
        background-color: var(--yellow-soft);
        border: 1px solid var(--yellow-border);
        border-left: 3px solid var(--yellow-main);
        border-radius: 6px;
        padding: 0.65rem 0.75rem;
        margin-bottom: 0.75rem;
    }

    .stApp .rag-summary-title {
        font-size: 0.7rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: var(--yellow-ink) !important;
        margin-bottom: 0.25rem;
    }

    .stApp .rag-summary-text {
        font-size: 0.82rem;
        color: var(--ink-main) !important;
        line-height: 1.45;
        margin: 0;
    }

    .rag-empty-card {
        background-color: var(--bg-card);
        border: 1px solid var(--border-main);
        border-radius: 8px;
        padding: 1.4rem 1.5rem;
        margin-bottom: 1rem;
    }

    .stApp .rag-empty-title {
        margin: 0 0 0.35rem 0 !important;
        font-size: 1.05rem !important;
        font-weight: 600 !important;
        color: var(--ink-main) !important;
    }

    .stApp .rag-empty-desc {
        margin: 0 0 1rem 0 !important;
        font-size: 0.9rem !important;
        color: var(--ink-muted) !important;
        line-height: 1.5;
    }

    .rag-steps {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 0.75rem;
    }

    .rag-step {
        border-radius: 6px;
        padding: 0.75rem 0.85rem;
        border: 1px solid var(--border-main);
    }

    .rag-step-orange {
        background-color: var(--orange-soft);
        border-color: var(--orange-border);
    }

    .rag-step-blue {
        background-color: var(--blue-soft);
        border-color: var(--blue-border);
    }

    .rag-step-yellow {
        background-color: var(--yellow-soft);
        border-color: var(--yellow-border);
    }

    .rag-step-num {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.25rem;
    }

    .stApp .rag-step-orange .rag-step-num {
        color: var(--orange-ink) !important;
    }

    .stApp .rag-step-blue .rag-step-num {
        color: var(--blue-ink) !important;
    }

    .stApp .rag-step-yellow .rag-step-num {
        color: var(--yellow-ink) !important;
    }

    .stApp .rag-step-text {
        font-size: 0.83rem;
        color: var(--ink-main) !important;
        line-height: 1.4;
        margin: 0;
    }

    .rag-rewrite-box {
        background-color: var(--orange-soft);
        border: 1px solid var(--orange-border);
        border-left: 3px solid var(--orange-main);
        border-radius: 6px;
        padding: 0.55rem 0.8rem;
        margin-top: 0.65rem;
        margin-bottom: 0.5rem;
    }

    .stApp .rag-rewrite-label {
        font-size: 0.68rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: var(--orange-ink) !important;
        margin-bottom: 0.18rem;
    }

    .stApp .rag-rewrite-text {
        font-size: 0.85rem;
        color: var(--ink-main) !important;
        font-weight: 500;
        line-height: 1.4;
        margin: 0;
    }

    .stApp .rag-rewrite-origin {
        font-size: 0.76rem;
        color: var(--ink-muted) !important;
        margin-top: 0.2rem;
    }

    .stApp .rag-direct-tag {
        display: inline-block;
        margin-top: 0.45rem;
        margin-bottom: 0.4rem;
        padding: 0.18rem 0.55rem;
        font-size: 0.72rem;
        font-weight: 600;
        color: var(--blue-ink) !important;
        background-color: var(--blue-soft);
        border: 1px solid var(--blue-border);
        border-radius: 4px;
    }

    .rag-source-card {
        background-color: var(--bg-card);
        border: 1px solid var(--border-main);
        border-left: 3px solid var(--blue-main);
        border-radius: 6px;
        padding: 0.65rem 0.85rem;
        margin-bottom: 0.5rem;
    }

    .stApp .rag-source-id {
        display: inline-block;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-size: 0.76rem;
        font-weight: 600;
        color: var(--blue-ink) !important;
        background-color: var(--blue-soft);
        border: 1px solid var(--blue-border);
        border-radius: 4px;
        padding: 0.12rem 0.45rem;
        margin-bottom: 0.4rem;
    }

    .stApp .rag-source-text {
        font-size: 0.84rem;
        color: var(--ink-main) !important;
        line-height: 1.5;
        margin: 0;
        white-space: pre-wrap;
    }

    @media (max-width: 720px) {
        .rag-header {
            flex-direction: column;
        }
        .rag-steps {
            grid-template-columns: 1fr;
        }
    }
</style>
"""

STARTER_PROMPTS = [
    "What is Northwind Robotics' remote work policy?",
    "How many days is that per week?",
    "And who approves it?",
]

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

if "pipeline" not in st.session_state:
    st.session_state.pipeline = ConversationalRAGPipeline()
if "messages" not in st.session_state:
    st.session_state.messages = []
if "indexed" not in st.session_state:
    st.session_state.indexed = False
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []
if "chunk_count" not in st.session_state:
    st.session_state.chunk_count = 0
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None


def format_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.1f} MB"


def format_pipeline_error(exc: Exception) -> str:
    msg = str(exc)
    lower = msg.lower()
    if "no credits remaining" in lower or "insufficient_quota" in lower or "429" in lower:
        return (
            "API quota exceeded (HTTP 429). Check your API billing credits or rate limit "
            "and try again."
        )
    if "invalid_api_key" in lower or "incorrect api key" in lower or "api_key_invalid" in lower or "401" in lower:
        return (
            "Authentication failed (HTTP 401). Check your API key in .env without quotes "
            "or extra spaces, then restart Streamlit."
        )
    return f"Request failed: {msg}"


def render_query_badge(original: str | None, rewritten: str | None) -> None:
    if not rewritten:
        return
    if original and rewritten.strip() != original.strip():
        safe_rewritten = html.escape(rewritten)
        safe_original = html.escape(original)
        st.markdown(
            f"""
<div class="rag-rewrite-box">
<div class="rag-rewrite-label">Rewritten query</div>
<p class="rag-rewrite-text">{safe_rewritten}</p>
<div class="rag-rewrite-origin">From: {safe_original}</div>
</div>
""",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<span class="rag-direct-tag">Direct query</span>',
            unsafe_allow_html=True,
        )


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})", expanded=False):
        for source in sources:
            chunk_id = html.escape(str(source.get("chunk_id", "unknown")))
            raw_text = str(source.get("text", ""))
            preview = raw_text[:350] + ("..." if len(raw_text) > 350 else "")
            safe_preview = html.escape(preview)
            st.markdown(
                f"""
<div class="rag-source-card">
<span class="rag-source-id">{chunk_id}</span>
<p class="rag-source-text">{safe_preview}</p>
</div>
""",
                unsafe_allow_html=True,
            )


def render_header() -> None:
    turns_count = len(st.session_state.pipeline.history.turns)
    if st.session_state.indexed:
        badge_html = '<span class="rag-badge rag-badge-ready">Knowledge base ready</span>'
    else:
        badge_html = '<span class="rag-badge rag-badge-pending">No documents indexed</span>'
    turn_label = "turn" if turns_count == 1 else "turns"
    turns_html = f'<span class="rag-badge">{turns_count} {turn_label}</span>'

    st.markdown(
        f"""
<div class="rag-header">
<div class="rag-title-wrap">
<h1 class="rag-title">Conversational RAG</h1>
<p class="rag-subtitle">Chat with your documents. Follow-up questions are rewritten into standalone queries before retrieval so pronouns and references resolve accurately.</p>
</div>
<div class="rag-status-group">
{badge_html}
{turns_html}
</div>
</div>
""",
        unsafe_allow_html=True,
    )


def render_empty_state() -> None:
    st.markdown(
        """
<div class="rag-empty-card">
<h2 class="rag-empty-title">Start a document conversation</h2>
<p class="rag-empty-desc">Upload one or multiple PDF, TXT, or CSV files in the sidebar (such as the sample files in data/sample/), build the knowledge base, and ask follow-up questions.</p>
<div class="rag-steps">
<div class="rag-step rag-step-orange">
<div class="rag-step-num">Step 1</div>
<p class="rag-step-text">Select multiple PDF, TXT, or CSV files and click Build knowledge base.</p>
</div>
<div class="rag-step rag-step-blue">
<div class="rag-step-num">Step 2</div>
<p class="rag-step-text">Ask an initial question. Turn 1 runs a direct retrieval call.</p>
</div>
<div class="rag-step rag-step-yellow">
<div class="rag-step-num">Step 3</div>
<p class="rag-step-text">Ask a follow-up and inspect the rewritten query box above the sources.</p>
</div>
</div>
</div>
""",
        unsafe_allow_html=True,
    )

    # if st.session_state.indexed:
    #     st.markdown(
    #         '<div class="rag-section-label">Try sample questions</div>',
    #         unsafe_allow_html=True,
    #     )
    #     cols = st.columns(3)
    #     for col, prompt in zip(cols, STARTER_PROMPTS):
    #         with col:
    #             if st.button(prompt, key=f"starter_{prompt}", use_container_width=True):
    #                 st.session_state.pending_prompt = prompt
    #                 st.rerun()


with st.sidebar:
    st.markdown('<div class="rag-section-label">1. Documents</div>', unsafe_allow_html=True)
    st.caption("Select one or multiple PDF, TXT, or CSV files (drag and drop or hold Ctrl to pick several).")

    uploaded_files = st.file_uploader(
        "Upload documents",
        type=["pdf", "txt", "csv"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if uploaded_files:
        count = len(uploaded_files)
        file_word = "file" if count == 1 else "files"
        st.markdown(
            f'<div class="rag-queue-note">{count} {file_word} selected for indexing</div>',
            unsafe_allow_html=True,
        )
        button_label = f"Build knowledge base ({count} {file_word})"
    else:
        button_label = "Build knowledge base"

    if st.button(
        button_label,
        type="primary",
        disabled=not uploaded_files,
        use_container_width=True,
    ):
        with st.spinner("Loading, chunking, and embedding..."):
            tmp_dir = Path(tempfile.mkdtemp())
            paths = []
            file_meta = []
            for uploaded in uploaded_files:
                dest = tmp_dir / uploaded.name
                raw = uploaded.getbuffer()
                dest.write_bytes(raw)
                paths.append(str(dest))
                file_meta.append({"name": uploaded.name, "size": format_size(len(raw))})
            try:
                n_chunks = st.session_state.pipeline.ingest(paths)
                st.session_state.indexed = True
                st.session_state.indexed_files = file_meta
                st.session_state.chunk_count = n_chunks
                st.success(f"Indexed {n_chunks} chunks from {len(uploaded_files)} file(s).")
            except Exception as exc:
                st.error(format_pipeline_error(exc))
                with st.expander("Technical details"):
                    st.code(f"{type(exc).__name__}: {exc}")

    if st.session_state.indexed and st.session_state.indexed_files:
        st.markdown('<div class="rag-section-label">Indexed files</div>', unsafe_allow_html=True)
        rows_html = "".join(
            f'<li class="rag-file-row">'
            f'<span class="rag-file-name">{html.escape(item["name"])}</span>'
            f'<span class="rag-file-size">{html.escape(item["size"])}</span>'
            f"</li>"
            for item in st.session_state.indexed_files
        )
        st.markdown(f'<ul class="rag-file-list">{rows_html}</ul>', unsafe_allow_html=True)

    st.divider()
    st.markdown('<div class="rag-section-label">2. Memory & Session</div>', unsafe_allow_html=True)

    turns_in_memory = len(st.session_state.pipeline.history.turns)
    st.markdown(
        f"""
<div class="rag-stat-grid">
<div class="rag-stat-box">
<div class="rag-stat-value">{st.session_state.chunk_count}</div>
<div class="rag-stat-label">Indexed chunks</div>
</div>
<div class="rag-stat-box">
<div class="rag-stat-value">{turns_in_memory}</div>
<div class="rag-stat-label">History turns</div>
</div>
</div>
""",
        unsafe_allow_html=True,
    )

    running_summary = st.session_state.pipeline.history.summary
    if running_summary:
        st.markdown(
            f"""
<div class="rag-summary-box">
<div class="rag-summary-title">Running memory summary</div>
<p class="rag-summary-text">{html.escape(str(running_summary))}</p>
</div>
""",
            unsafe_allow_html=True,
        )

    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pending_prompt = None
        st.session_state.pipeline.history.turns = []
        st.session_state.pipeline.history.summary = None
        st.rerun()


render_header()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            render_query_badge(message.get("original"), message.get("rewritten"))
            render_sources(message.get("sources", []))

placeholder_text = (
    "Ask a question, then try a follow-up..."
    if st.session_state.indexed
    else "Upload documents and click Build knowledge base first..."
)
chat_prompt = st.chat_input(placeholder_text, disabled=not st.session_state.indexed)
question = st.session_state.pending_prompt or chat_prompt
st.session_state.pending_prompt = None

if not st.session_state.messages and not question:
    render_empty_state()

if question:
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Rewriting query and searching documents..."):
                result = st.session_state.pipeline.ask(question)
            st.markdown(result.answer)
            render_query_badge(question, result.standalone_question)
            render_sources(result.sources)

            st.session_state.messages.append({"role": "user", "content": question})
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": result.answer,
                    "sources": result.sources,
                    "original": question,
                    "rewritten": result.standalone_question,
                }
            )
            st.rerun()
        except Exception as exc:
            st.error(format_pipeline_error(exc))
            with st.expander("Technical details"):
                st.code(f"{type(exc).__name__}: {exc}")