"""Polished Streamlit Multi-Document RAG Capstone UI for W7D5."""

from __future__ import annotations

from pathlib import Path
import sys

import streamlit as st

_WEEKLY_DIR = Path(__file__).resolve().parents[2]
if str(_WEEKLY_DIR) not in sys.path:
    sys.path.insert(0, str(_WEEKLY_DIR))

from W7_shared.ollama_client import (
    DEFAULT_ALT_CHAT_MODEL,
    DEFAULT_CHAT_MODEL,
    OllamaAPIClient,
    OllamaError,
)
from W7D5.src.capstone_engine import CapstoneRAGService, DocumentInput


st.set_page_config(
    page_title="W7D5 Multi-Document RAG Capstone",
    page_icon="RAG",
    layout="wide",
)


def get_service() -> CapstoneRAGService:
    """Create or retrieve session-cached CapstoneRAGService."""
    if "w7d5_service" not in st.session_state:
        st.session_state["w7d5_service"] = CapstoneRAGService()
    return st.session_state["w7d5_service"]


def render_app() -> None:
    st.markdown(
        """
        <div style="padding:1.1rem 1.4rem;border-radius:12px;
        background:linear-gradient(120deg,#1a365d,#2b6cb0);color:#ffffff;margin-bottom:1rem;">
          <h2 style="margin:0;font-size:1.55rem;">Cynaris W7D5 — Multi-Document RAG Capstone</h2>
          <p style="margin:0.3rem 0 0 0;opacity:0.92;font-size:0.95rem;">
            Haystack BM25 + ChromaDB Persistent Dense Store + LlamaIndex + LangGraph + Local Ollama
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    service = get_service()
    ollama_ok = OllamaAPIClient().is_available(timeout_s=2.0)

    with st.sidebar:
        st.subheader("Runtime & Model Controls")
        if ollama_ok:
            st.success("Ollama Daemon: Online (127.0.0.1:11434)")
        else:
            st.warning("Ollama Daemon: Offline or Unreachable")

        model_choice = st.selectbox(
            "Local Chat Model",
            options=[DEFAULT_CHAT_MODEL, DEFAULT_ALT_CHAT_MODEL],
            index=0,
        )
        retrieval_mode = st.selectbox(
            "Retrieval Strategy",
            options=["hybrid", "dense", "bm25"],
            format_func=lambda x: {
                "hybrid": "Hybrid (Haystack BM25 + Chroma RRF)",
                "dense": "Dense (Chroma + nomic-embed-text)",
                "bm25": "Sparse (Haystack InMemoryBM25)",
            }[x],
        )
        top_k = st.slider("Top-K Passages", min_value=1, max_value=6, value=3)

        st.divider()
        st.subheader("Document Ingestion")
        uploaded = st.file_uploader(
            "Upload PDF / TXT / MD files",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
        )
        if st.button("Index Uploaded Files", use_container_width=True, disabled=not uploaded):
            try:
                payloads = [DocumentInput(filename=f.name, data=f.getvalue()) for f in uploaded]
                with st.spinner("Chunking, deduplicating, and embedding into ChromaDB..."):
                    res = service.ingest_files(payloads)
                st.success(
                    f"Added {res['added_chunks']} chunks ({res['skipped_duplicates']} duplicates skipped) in {res['ingestion_ms']} ms."
                )
            except Exception as exc:
                st.error(f"Ingestion failed: {exc}")

        if st.button("Load Shared 5-PDF Week 7 Corpus", use_container_width=True):
            try:
                with st.spinner("Loading 5 Week 7 PDFs into persistent Chroma + BM25 stores..."):
                    res = service.ingest_shared_w7_pdfs()
                st.success(
                    f"Indexed 5 PDFs: +{res['added_chunks']} chunks ({res['skipped_duplicates']} duplicate chunks skipped)."
                )
            except Exception as exc:
                st.error(f"Corpus load failed: {exc}")

        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("Clear Memory", use_container_width=True):
                service.conversation_history.clear()
                st.session_state["w7d5_turns"] = []
                st.info("Conversation history cleared.")
        with col_b:
            if st.button("Reset Index", use_container_width=True):
                service.clear_index()
                st.session_state["w7d5_turns"] = []
                st.warning("Vector index and history reset.")

    stats = service.get_corpus_stats()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Indexed Files", stats["unique_files"])
    m2.metric("Stored Chunks", stats["total_chunks"])
    m3.metric("Conversation Turns", len(st.session_state.get("w7d5_turns", [])))
    m4.metric("Active Model", model_choice)

    if stats["total_chunks"] == 0:
        st.info(
            "Vector store is currently empty. Upload PDF/TXT documents or click **Load Shared 5-PDF Week 7 Corpus** in the sidebar to begin."
        )

    turns = st.session_state.setdefault("w7d5_turns", [])
    for turn in turns:
        with st.chat_message("user"):
            st.write(turn["question"])
        with st.chat_message("assistant"):
            if turn.get("abstained"):
                st.warning(f"Grounded Abstention ({turn.get('abstain_reason', '')}): {turn['answer']}")
            else:
                st.write(turn["answer"])
            st.caption(
                f"Mode={turn['retrieval_mode']} | Retrieval={turn['retrieval_ms']} ms | Generation={turn['generation_ms']} ms"
            )
            if turn.get("citations"):
                with st.expander(f"Retrieved Source Citations ({len(turn['citations'])})"):
                    for c in turn["citations"]:
                        st.markdown(
                            f"- **{c['source']}** (p.{c['page_number']}, score=`{c['score']}`): {c['text'][:220]}..."
                        )

    prompt = st.chat_input("Ask a question across your indexed documents (supports follow-ups)...")
    if prompt:
        with st.chat_message("user"):
            st.write(prompt)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Running LangGraph retrieval + grounded generation..."):
                    out = service.ask(prompt, retrieval_mode=retrieval_mode, top_k=top_k, model=model_choice)
                turns.append(out)
                if out["abstained"]:
                    st.warning(f"Grounded Abstention ({out['abstain_reason']}): {out['answer']}")
                else:
                    st.write(out["answer"])
                st.caption(
                    f"Mode={out['retrieval_mode']} | Retrieval={out['retrieval_ms']} ms | Generation={out['generation_ms']} ms"
                )
                if out["citations"]:
                    with st.expander(f"Retrieved Source Citations ({len(out['citations'])})"):
                        for c in out["citations"]:
                            st.markdown(
                                f"- **{c['source']}** (p.{c['page_number']}, score=`{c['score']}`): {c['text'][:220]}..."
                            )
            except OllamaError as exc:
                st.error(f"Ollama inference unavailable: {exc}")
            except Exception as exc:
                st.error(f"Unexpected query failure: {exc}")


if __name__ == "__main__":
    render_app()
