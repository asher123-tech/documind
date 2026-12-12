"""DocuMind Streamlit frontend for contract & compliance Q&A."""

from pathlib import Path
import sys
from typing import Any
import uuid

import requests
import streamlit as st

# Ensure repo root is importable whether launched via `streamlit run ui/app.py` or AppTest.
_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

from ui import api_client  # noqa: E402

MODE_OPTIONS: dict[str, str] = {
    "hybrid_rerank": "Hybrid + Rerank",
    "hybrid": "Hybrid (RRF)",
    "vector": "Vector",
    "bm25": "BM25",
}

SUGGESTED_QUESTIONS: dict[str, str] = {
    ":material/gavel: Governing law": "What is the governing law in the agreements?",
    ":material/event_busy: Termination notice": "How much notice is required to terminate the agreement?",
    ":material/lock: Confidentiality": "What are the confidentiality obligations and duration?",
}

st.set_page_config(
    page_title="DocuMind — Contract & Compliance Q&A",
    page_icon=":material/description:",
    layout="wide",
)

st.session_state.setdefault("messages", [])

# Fetch backend health & available documents once per rerun
health_data: dict[str, Any] | None = None
health_error: str | None = None
try:
    health_data = api_client.fetch_health()
except requests.RequestException as exc:
    health_error = f"Cannot reach DocuMind API at {api_client.get_api_url()} ({exc})."

documents: list[str] = health_data.get("documents", []) if health_data else []
chunks_indexed: int = int(health_data.get("chunks_indexed", 0)) if health_data else 0

with st.sidebar:
    st.title(":material/description: DocuMind")
    st.caption("Contract & compliance RAG with verified citations.")

    if health_data:
        st.success(f"API connected — {chunks_indexed} chunks across {len(documents)} PDFs")
    else:
        st.error(health_error or "API unavailable.")

    st.divider()
    st.subheader("Retrieval settings")

    selected_mode = st.segmented_control(
        "Retrieval mode",
        options=list(MODE_OPTIONS.keys()),
        format_func=lambda key: MODE_OPTIONS[key],
        default="hybrid_rerank",
        key="retrieval_mode",
    )
    if not selected_mode:
        selected_mode = "hybrid_rerank"

    doc_choices = ["All documents"] + documents
    selected_doc = st.selectbox(
        "Filter by document",
        options=doc_choices,
        key="source_filter",
    )

    top_k = st.slider(
        "Top-K retrieved chunks",
        min_value=1,
        max_value=10,
        value=5,
        key="top_k",
    )

    st.divider()
    st.subheader("Upload or re-index PDFs")

    uploaded = st.file_uploader(
        "Upload contract PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        key="pdf_uploader",
    )
    reset_index = st.checkbox(
        "Reset existing index before ingesting",
        value=False,
        key="reset_index",
    )

    if st.button(
        "Ingest uploaded PDFs",
        icon=":material/upload_file:",
        width="stretch",
        disabled=not uploaded,
        key="ingest_upload_btn",
    ):
        with st.spinner("Extracting pages, chunking, and indexing..."):
            try:
                payload = [(f.name, f.getvalue()) for f in uploaded]
                res = api_client.ingest_files(payload, reset=reset_index)
                st.success(
                    f"Indexed {res['chunks_indexed']} chunks from "
                    f"{res['files_processed']} PDF(s)."
                )
                st.rerun()
            except requests.RequestException as exc:
                st.error(f"Ingestion failed: {exc}")

    if st.button(
        "Re-index data/ folder",
        icon=":material/sync:",
        width="stretch",
        key="reindex_dir_btn",
    ):
        with st.spinner("Indexing PDFs from data/ ..."):
            try:
                res = api_client.ingest_files([], reset=reset_index)
                st.success(
                    f"Indexed {res['chunks_indexed']} chunks from "
                    f"{res['files_processed']} PDF(s)."
                )
                st.rerun()
            except requests.RequestException as exc:
                st.error(f"Directory re-index failed: {exc}")

    if st.session_state.messages:
        st.divider()
        if st.button(
            "Clear conversation",
            icon=":material/delete:",
            width="stretch",
            key="clear_chat_btn",
        ):
            st.session_state.messages = []
            st.rerun()


def _render_assistant_evidence(msg: dict[str, Any]) -> None:
    """Render verified citations and raw retrieved source chunks for a reply."""
    citations = msg.get("citations") or []
    retrieved_chunks = msg.get("retrieved_chunks") or []
    mode_used = msg.get("retrieval_mode", "")

    if msg.get("abstained"):
        st.info("No sufficiently grounded answer found in the selected documents.")

    if citations:
        with st.expander(f"Verified citations ({len(citations)})", expanded=True):
            for idx, cite in enumerate(citations, start=1):
                with st.container(border=True):
                    st.markdown(
                        f"**{idx}. `{cite['source']}` — Page {cite['page']}** "
                        f"(score: `{cite['score']:.3f}`)"
                    )
                    st.caption(f"\"{cite['quote']}\"")

    if retrieved_chunks:
        label = f"Retrieved source passages ({len(retrieved_chunks)} via {mode_used})"
        with st.expander(label, expanded=False):
            for idx, ch in enumerate(retrieved_chunks, start=1):
                with st.container(border=True):
                    st.markdown(
                        f"**Passage {idx}:** `{ch['source']}` — Page {ch['page']} "
                        f"| chunk `{ch['chunk_id']}` | score `{ch['score']:.4f}`"
                    )
                    st.text(ch["text"])


st.header("Contract & compliance Q&A")
st.caption(
    "Ask questions in plain English. Answers cite `[document, page]` and refuse to guess when unsupported."
)

# Replay chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            _render_assistant_evidence(msg)

prompt = st.chat_input(
    "Ask a question about your contracts or compliance documents...",
    submit_mode="disable",
    key="chat_input",
)

if not st.session_state.messages:
    suggestions_slot = st.empty()
    picked = suggestions_slot.pills(
        "Example questions",
        list(SUGGESTED_QUESTIONS.keys()),
        label_visibility="collapsed",
        key="starter_pills",
    )
    if picked and not prompt:
        prompt = SUGGESTED_QUESTIONS[picked]
    if prompt:
        suggestions_slot.empty()

if prompt:
    st.session_state.messages.append(
        {"id": uuid.uuid4().hex, "role": "user", "content": prompt}
    )
    with st.chat_message("user"):
        st.markdown(prompt)

    source_arg = None if selected_doc == "All documents" else selected_doc

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating grounded answer..."):
            try:
                reply = api_client.ask_question(
                    question=prompt,
                    mode=selected_mode,
                    top_k=top_k,
                    source_filter=source_arg,
                )
                st.markdown(reply["answer"])
                assistant_msg = {
                    "id": uuid.uuid4().hex,
                    "role": "assistant",
                    "content": reply["answer"],
                    "abstained": reply.get("abstained", False),
                    "retrieval_mode": reply.get("retrieval_mode", selected_mode),
                    "citations": reply.get("citations", []),
                    "retrieved_chunks": reply.get("retrieved_chunks", []),
                }
                _render_assistant_evidence(assistant_msg)
                st.session_state.messages.append(assistant_msg)
            except requests.HTTPError as exc:
                detail = exc.response.text if exc.response is not None else str(exc)
                st.error(f"API error: {detail}")
            except requests.RequestException as exc:
                st.error(f"Could not reach DocuMind API: {exc}")
