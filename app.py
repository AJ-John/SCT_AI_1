
"""
SkillCraft RAG Studio
Hybrid Retrieval-Augmented Generation with grounded citations.
"""

from __future__ import annotations

import io
import os
import traceback
from pathlib import Path
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv

from pipeline import Answer, MAX_FILES, SkillCraftRAGStudio


# ============================================================
# CONFIGURATION
# ============================================================

MAX_FILE_BYTES = 20 * 1024 * 1024

BASE_DIR = Path(__file__).resolve().parent

# Load API key from local .env file
load_dotenv(BASE_DIR / ".env", override=False)

st.set_page_config(
    page_title="SkillCraft RAG Studio",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)



# ============================================================
# VISUAL DESIGN SYSTEM — UI/UX ONLY
# ============================================================

st.markdown(
    """
    <style>
    :root {
        --sc-accent: #16a34a;
        --sc-accent-dark: #15803d;
        --sc-text: #e5e7eb;
        --sc-muted: #94a3b8;
        --sc-border: rgba(148, 163, 184, 0.18);
        --sc-panel: rgba(30, 41, 59, 0.42);
    }

    .stApp {
        background:
            radial-gradient(ellipse at 12% 0%, rgba(22,163,74,.10), transparent 34%),
            radial-gradient(ellipse at 92% 12%, rgba(14,165,233,.07), transparent 28%);
    }

    .block-container {
        max-width: 1180px;
        padding-top: 2.1rem;
        padding-bottom: 3rem;
    }

    [data-testid="stSidebar"] {
        border-right: 1px solid var(--sc-border);
        background: rgba(15, 23, 42, 0.72);
    }
    [data-testid="stSidebar"] .block-container {
        padding-top: 1.7rem;
    }

    h1, h2, h3 {
        letter-spacing: -0.035em;
        font-weight: 700 !important;
    }
    h1 {
        font-size: clamp(2rem, 4vw, 2.8rem) !important;
        line-height: 1.12 !important;
        margin-bottom: .45rem !important;
    }
    h2 { font-size: 1.45rem !important; }
    h3 { font-size: 1.08rem !important; }

    [data-testid="stCaptionContainer"] p,
    .stCaption {
        color: var(--sc-muted);
    }

    [data-testid="stFileUploader"] {
        border: 1px dashed rgba(34,197,94,.48);
        border-radius: 16px;
        padding: .45rem;
        background: rgba(22,163,74,.045);
    }
    [data-testid="stFileUploader"]:hover {
        border-color: rgba(34,197,94,.8);
        background: rgba(22,163,74,.075);
    }

    .stButton > button, .stDownloadButton > button {
        border-radius: 11px;
        min-height: 2.65rem;
        font-weight: 600;
        border: 1px solid var(--sc-border);
        transition: border-color .15s ease, transform .15s ease, box-shadow .15s ease;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        border-color: rgba(34,197,94,.7);
        transform: translateY(-1px);
        box-shadow: 0 5px 18px rgba(0,0,0,.16);
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #16a34a, #15803d);
        border: 0;
        color: white;
    }

    [data-testid="stAlert"] {
        border-radius: 13px;
        border-width: 1px;
    }
    [data-testid="stExpander"] {
        border: 1px solid var(--sc-border);
        border-radius: 13px;
        overflow: hidden;
        background: rgba(15,23,42,.24);
    }
    [data-testid="stMetric"] {
        background: var(--sc-panel);
        border: 1px solid var(--sc-border);
        padding: 13px 15px;
        border-radius: 13px;
    }
    [data-testid="stChatMessage"] {
        border: 1px solid rgba(148,163,184,.12);
        border-radius: 16px;
        padding: .9rem 1rem;
        margin-bottom: .8rem;
        background: rgba(15,23,42,.22);
    }
    [data-testid="stChatInput"] {
        border-radius: 14px;
    }
    [data-testid="stChatInput"] textarea {
        border-radius: 14px;
    }
    hr {
        border-color: var(--sc-border);
        margin: 1.15rem 0;
    }
    [data-testid="stMarkdownContainer"] p {
        line-height: 1.68;
    }
    code {
        border-radius: 6px;
    }

    @media (max-width: 768px) {
        .block-container {
            padding: 1.25rem 1rem 2rem;
        }
        [data-testid="stSidebar"] .block-container {
            padding-top: 1rem;
        }
        h1 { font-size: 1.9rem !important; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# API KEY CONFIGURATION
# ============================================================

def _api_key() -> str | None:
    """Read Groq API key from the local .env file."""

    key = os.getenv("GROQ_API_KEY")

    if not key:
        return None

    key = key.strip()

    return key if key else None


# ============================================================
# SESSION STATE
# ============================================================

if "engine" not in st.session_state:
    st.session_state.engine = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "ingested_files" not in st.session_state:
    st.session_state.ingested_files = []

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None


# ============================================================
# CONVERSATION HISTORY
# ============================================================

def _history_text(limit: int = 6) -> str:

    messages = st.session_state.messages[-limit:]

    lines = []

    for message in messages:

        role = (
            "User"
            if message["role"] == "user"
            else "Assistant"
        )

        lines.append(
            f"{role}: {message['content']}"
        )

    return "\n".join(lines)


# ============================================================
# MARKDOWN EXPORT
# ============================================================

def _markdown_export() -> str:

    lines = [
        "# SkillCraft RAG Studio Conversation",
        f"_Exported {datetime.now().strftime('%Y-%m-%d %H:%M')}_",
        "",
        f"**Documents:** {', '.join(st.session_state.ingested_files) or '(none)'}",
        "",
        "---",
        "",
    ]

    for message in st.session_state.messages:

        if message["role"] == "user":

            lines.append(
                f"### User Question\n{message['content']}\n"
            )

        else:

            lines.append(
                f"### Assistant Answer\n{message['content']}\n"
            )

            answer: Answer | None = message.get("answer")

            if answer and answer.citations:

                lines.append("**Source Citations**")

                for citation in answer.citations:

                    lines.append(
                        f"- [{citation.marker}] "
                        f"{citation.source} "
                        f"· Page {citation.page} — "
                        f"\"{citation.excerpt}\""
                    )

                lines.append("")

    return "\n".join(lines)


# ============================================================
# ANSWER RENDERING
# ============================================================

def _render_answer(
    answer: Answer,
    key_prefix: str
) -> None:

    st.markdown(answer.text)

    # Source citations
    if answer.citations:

        with st.expander(
            f"🔎 View {len(answer.citations)} source citations"
        ):

            for citation in answer.citations:

                st.markdown(
                    f"**[{citation.marker}] "
                    f"{citation.source} — "
                    f"Page {citation.page}** "
                    f"<span style='color:#94a3b8;font-size:0.85em'>"
                    f"Score {citation.score:+.2f}</span>",
                    unsafe_allow_html=True,
                )

                st.markdown(
                    f"> {citation.excerpt}"
                )

    # Suggested follow-up questions
    if answer.followups:

        st.markdown("**Suggested follow-up questions**")

        columns = st.columns(len(answer.followups))

        for index, (column, question) in enumerate(
            zip(columns, answer.followups)
        ):

            if column.button(
                question,
                key=f"{key_prefix}_{index}"
            ):

                st.session_state.pending_question = question

                st.rerun()


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown("## 📚 SkillCraft RAG Studio")

    st.caption(
        "AI-powered document intelligence using "
        "hybrid retrieval, cross-encoder reranking "
        "and grounded citations."
    )

    st.divider()

    # API configuration
    api_key = _api_key()

    if not api_key:

        st.error(
            "Groq API key not detected. "
            "Check the GROQ_API_KEY entry in your .env file."
        )

    else:

        st.success(
            "Groq API configuration detected."
        )

    st.divider()

    # PDF upload
    st.markdown("### 📄 Upload Documents")

    pdf_files = st.file_uploader(
        "Upload one or more PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
    )

    oversized_files = [
        file.name
        for file in pdf_files or []
        if file.size > MAX_FILE_BYTES
    ]

    too_many_files = (
        len(pdf_files or []) > MAX_FILES
    )

    if too_many_files:

        st.error(
            f"Upload at most {MAX_FILES} PDFs at a time."
        )

    if oversized_files:

        st.error(
            "Each PDF must be 20 MB or smaller: "
            + ", ".join(oversized_files)
        )

    # Data disclosure
    st.info(
        "Privacy notice: PDF text is processed locally for "
        "extraction, embeddings and retrieval. Relevant text "
        "is sent to Groq for answer and follow-up generation. "
        "A local cross-encoder "
        "reranks retrieved chunks. Do not upload confidential "
        "or sensitive documents."
    )

    data_consent = st.checkbox(
        "I confirm these PDFs contain no confidential, "
        "regulated or personal data."
    )

    # Process documents
    process_disabled = (
        not pdf_files
        or not api_key
        or not data_consent
        or too_many_files
        or bool(oversized_files)
    )

    if st.button(
        "⚡ Process Documents",
        type="primary",
        use_container_width=True,
        disabled=process_disabled,
    ):

        with st.spinner(
            "Extracting, chunking, embedding and indexing documents..."
        ):

            try:

                engine = SkillCraftRAGStudio(
                    api_key=api_key
                )

                engine.ingest(
                    (
                        file.name,
                        io.BytesIO(file.getvalue())
                    )
                    for file in pdf_files
                )

                st.session_state.engine = engine

                st.session_state.ingested_files = [
                    file.name
                    for file in pdf_files
                ]

                st.session_state.messages = []

                st.success(
                    f"Successfully indexed {len(pdf_files)} document(s)."
                )

            except Exception as error:

                st.error(
                    f"Document processing failed: {error}"
                )

                # Show full traceback in the application
                st.error("Full error details:")

                st.exception(error)

                # Print full traceback in VS Code terminal
                traceback.print_exc()

    # Document summaries
    if st.session_state.engine:

        st.divider()

        st.markdown("### 📚 Document Summaries")

        for name, summary in (
            st.session_state.engine.summaries.items()
        ):

            with st.expander(name):

                st.write(summary)

        # Session statistics
        st.divider()

        st.markdown("### 📊 Session Statistics")

        engine = st.session_state.engine

        columns = st.columns(2)

        columns[0].metric(
            "Input Tokens",
            f"{engine.total_tokens_in:,}"
        )

        columns[1].metric(
            "Output Tokens",
            f"{engine.total_tokens_out:,}"
        )

        # Export conversation
        st.divider()

        st.download_button(
            "⬇️ Export Conversation",
            data=_markdown_export(),
            file_name="skillcraft_rag_conversation.md",
            mime="text/markdown",
            use_container_width=True,
            disabled=not st.session_state.messages,
        )

        # Clear conversation
        if st.button(
            "🗑️ Clear Conversation",
            use_container_width=True,
        ):

            st.session_state.messages = []

            st.rerun()


# ============================================================
# MAIN APPLICATION
# ============================================================

st.title("📚 SkillCraft RAG Studio")

st.caption(
    "Document intelligence powered by hybrid retrieval "
    "and grounded AI answers."
)

st.markdown(
    """
    <div style="
        margin-top: 1rem;
        padding: 1rem 1.2rem;
        border: 1px solid rgba(34,197,94,.24);
        border-radius: 15px;
        background: linear-gradient(110deg, rgba(22,163,74,.10), rgba(15,23,42,.18));
    ">
        <div style="font-size:.72rem; font-weight:700; letter-spacing:.11em;
                    text-transform:uppercase; color:#4ade80; margin-bottom:.55rem;">
            Document intelligence pipeline
        </div>
        <div style="font-size:.91rem; line-height:1.8; color:inherit;">
            PDF documents <span style="color:#4ade80">→</span>
            Text extraction <span style="color:#4ade80">→</span>
            Chunking <span style="color:#4ade80">→</span>
            Hybrid retrieval <span style="color:#4ade80">→</span>
            Reranking <span style="color:#4ade80">→</span>
            Groq AI <span style="color:#4ade80">→</span>
            Grounded answers
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.divider()


# ============================================================
# INITIAL SCREEN
# ============================================================

if st.session_state.engine is None:

    st.info(
        "👈 Upload your PDF documents in the sidebar, "
        "confirm the data notice and click "
        "**Process Documents** to get started."
    )

    st.stop()


# ============================================================
# DISPLAY CHAT HISTORY
# ============================================================

for index, message in enumerate(
    st.session_state.messages
):

    with st.chat_message(message["role"]):

        if message["role"] == "user":

            st.markdown(
                message["content"]
            )

        else:

            answer: Answer | None = message.get("answer")

            if answer:

                _render_answer(
                    answer,
                    key_prefix=f"past_{index}"
                )

            else:

                st.markdown(
                    message["content"]
                )


# ============================================================
# CHAT INPUT AND FOLLOW-UP QUESTIONS
# ============================================================

prompt = st.session_state.pending_question

st.session_state.pending_question = None

if not prompt:

    prompt = st.chat_input(
        "Ask a question about your uploaded documents..."
    )


if prompt:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": prompt,
        }
    )

    with st.chat_message("user"):

        st.markdown(prompt)

    with st.chat_message("assistant"):

        with st.spinner(
            "Searching documents, reranking and generating your answer..."
        ):

            try:

                answer = st.session_state.engine.ask(
                    prompt,
                    history=_history_text(limit=6),
                )

            except Exception as error:

                st.error(
                    f"Answer generation failed: {error}"
                )

                st.exception(error)

                traceback.print_exc()

                st.stop()

        _render_answer(
            answer,
            key_prefix=f"new_{len(st.session_state.messages)}"
        )

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer.text,
            "answer": answer,
        }
    )
