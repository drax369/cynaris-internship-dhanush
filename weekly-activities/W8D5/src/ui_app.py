"""Polished Streamlit UI for W8D5 Local AI Research Assistant (Ollama + ChromaDB + Hybrid RAG)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import requests
import streamlit as st

WEEKLY_ACTIVITIES_ROOT = Path(__file__).resolve().parents[2]
if str(WEEKLY_ACTIVITIES_ROOT) not in sys.path:
    sys.path.insert(0, str(WEEKLY_ACTIVITIES_ROOT))

from W8D5.src.assistant_service import LocalResearchAssistant
from W8D5.src.config import DEFAULT_CHROMA_DIR, W8D5Settings
from W8D5.src.ingestion import IngestionError

CUSTOM_CSS = """
<style>
.hero-card {
  background: linear-gradient(120deg, #0f172a 0%, #1e1b4b 58%, #312e81 100%);
  color: #f8fafc;
  border-radius: 14px;
  padding: 20px 24px;
  margin-bottom: 18px;
  border: 1px solid rgba(129, 140, 248, 0.35);
}
.hero-title { font-size: 1.45rem; font-weight: 700; margin-bottom: 6px; letter-spacing: -0.01em; }
.hero-sub { font-size: 0.92rem; color: #cbd5e1; margin-bottom: 12px; }
.badge-row { display: flex; flex-wrap: wrap; gap: 8px; }
.local-badge {
  display: inline-block;
  padding: 3px 10px;
  border-radius: 999px;
  font-size: 0.78rem;
  font-weight: 600;
  background: rgba(16, 185, 129, 0.16);
  color: #6ee7b7;
  border: 1px solid rgba(110, 231, 183, 0.35);
}
.mode-badge {
  display: inline-block;
  padding: 3px 10px;
  border-radius: 999px;
  font-size: 0.78rem;
  font-weight: 600;
  background: rgba(165, 180, 252, 0.18);
  color: #e0e7ff;
  border: 1px solid rgba(165, 180, 252, 0.35);
}
.cite-pill {
  display: inline-block;
  padding: 2px 8px;
  margin: 2px 4px 2px 0;
  border-radius: 6px;
  font-size: 0.78rem;
  background: #eef2ff;
  color: #3730a3;
  border: 1px solid #c7d2fe;
}
</style>
"""


def _get_assistant() -> LocalResearchAssistant:
    if "w8d5_assistant" not in st.session_state:
        st.session_state["w8d5_assistant"] = LocalResearchAssistant(
            persist_dir=DEFAULT_CHROMA_DIR,
            settings=W8D5Settings(),
        )
    return st.session_state["w8d5_assistant"]


def _render_sidebar(assistant: LocalResearchAssistant) -> tuple[str, int]:
    with st.sidebar:
        st.header("Knowledge Base & Controls")
        retrieval_mode = st.selectbox(
            "Retrieval Mode",
            options=["hybrid", "dense", "bm25"],
            index=0,
            help="Hybrid fuses ChromaDB cosine similarity with Okapi BM25 via RRF.",
        )
        top_k = st.slider("Top-K Evidence Passages", min_value=1, max_value=8, value=4)

        st.divider()
        st.subheader("Ingest Documents")
        if st.button("Load Sample Research Corpus", use_container_width=True):
            with st.spinner("Indexing PDF, Markdown, and TXT research notes..."):
                results = assistant.ingest_sample_corpus()
            added = sum(1 for r in results if not r["duplicate_skipped"])
            skipped = sum(1 for r in results if r["duplicate_skipped"])
            st.success(f"Sample corpus processed: {added} newly indexed, {skipped} skipped (SHA-256 dedup).")

        uploads = st.file_uploader(
            "Upload PDF, TXT, or Markdown",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
        )
        if uploads:
            for item in uploads:
                try:
                    res = assistant.ingest_uploaded_bytes(item.name, item.getvalue())
                    if res["duplicate_skipped"]:
                        st.info(f"Duplicate skipped (SHA-256 match): {item.name}")
                    else:
                        st.success(f"Indexed {item.name} ({res['chunks_added']} chunks)")
                except IngestionError as exc:
                    st.error(f"Rejected {item.name}: {exc}")

        st.divider()
        st.subheader("Indexed Documents")
        docs = assistant.list_documents()
        if not docs:
            st.caption("No documents indexed yet. Upload files or load the sample corpus.")
        else:
            for doc in docs:
                col_meta, col_del = st.columns([4, 1])
                with col_meta:
                    st.markdown(
                        f"**{doc['source']}**  \n"
                        f"`{doc['file_type'].upper()}` · {doc['chunk_count']} chunks · `{doc['sha256'][:8]}`"
                    )
                with col_del:
                    if st.button("Del", key=f"del_{doc['doc_id']}", help=f"Remove {doc['source']}"):
                        assistant.delete_document(doc["doc_id"])
                        st.rerun()

        st.divider()
        st.subheader("Conversation Export")
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            if st.button("Clear Chat", use_container_width=True):
                assistant.clear_history()
                st.rerun()
        with col_c2:
            st.download_button(
                "JSON",
                data=assistant.export_conversation_json(),
                file_name="w8d5_research_chat.json",
                mime="application/json",
                use_container_width=True,
            )
        st.download_button(
            "Download Markdown Transcript",
            data=assistant.export_conversation_markdown(),
            file_name="w8d5_research_chat.md",
            mime="text/markdown",
            use_container_width=True,
        )
    return retrieval_mode, top_k


def _render_turn(turn: dict[str, Any]) -> None:
    with st.chat_message("user"):
        st.markdown(turn["question"])
    with st.chat_message("assistant"):
        if turn["security_warnings"]:
            for warn in turn["security_warnings"]:
                st.warning(f"Security Quarantine Notice: {warn}")
        st.markdown(turn["answer"])

        if turn["abstained"]:
            st.info(
                f"Abstained explicitly ({turn['retrieval_mode']} | top dense sim: {turn['top_dense_similarity']:.3f} | {turn['latency_ms']} ms)."
            )
        elif turn["citations"]:
            pills = "".join(f'<span class="cite-pill">{c}</span>' for c in turn["citations"])
            st.markdown(pills, unsafe_allow_html=True)
            st.caption(
                f"Mode: {turn['retrieval_mode']} · Top Dense Sim: {turn['top_dense_similarity']:.3f} · "
                f"Top RRF: {turn['top_rrf_score']:.4f} · Latency: {turn['latency_ms']} ms"
            )

        passages = turn.get("evidence_passages", [])
        if passages:
            with st.expander(f"Retrieved Context Passages ({len(passages)})"):
                for p in passages:
                    st.markdown(
                        f"**Rank {p['rank']} — {p['source']} ({p['page_or_section']})** | "
                        f"RRF `{p['rrf_score']}` · Dense `{p['dense_similarity']}` · BM25 `{p['bm25_score']}`"
                    )
                    st.code(p["text"], language="text")


def run_app() -> None:
    st.set_page_config(
        page_title="W8D5 Local AI Research Assistant",
        page_icon="microscope",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    assistant = _get_assistant()
    retrieval_mode, top_k = _render_sidebar(assistant)
    stats = assistant.get_kb_stats()
    ollama_health = assistant.check_ollama_health()

    st.markdown(
        """
        <div class="hero-card">
          <div class="hero-title">Local AI Research Assistant Capstone (W8D5)</div>
          <div class="hero-sub">
            Grounded multi-format research Q&amp;A over local PDF, TXT, and Markdown documents with persistent vector storage and prompt-injection defense.
          </div>
          <div class="badge-row">
            <span class="local-badge">100% Local Ollama Inference (No External Cloud APIs)</span>
            <span class="mode-badge">ChromaDB Persistent Cosine + Okapi BM25 RRF</span>
            <span class="mode-badge">SHA-256 Deduplication &amp; Abstention Guard</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Indexed Docs", stats["document_count"])
    k2.metric("Stored Chunks", stats["chroma_chunks"])
    k3.metric(
        "Ollama Local LLM",
        assistant.settings.chat_model if ollama_health.get("reachable") else "Offline",
        delta="Connected" if ollama_health.get("reachable") else "Unreachable",
        delta_color="normal" if ollama_health.get("reachable") else "inverse",
    )
    k4.metric("Conversation Turns", stats["history_turns"])

    if not ollama_health.get("reachable"):
        st.error(
            "Local Ollama daemon at 127.0.0.1:11434 is currently unreachable. "
            "Start Ollama locally to embed uploaded documents and generate answers."
        )

    history = assistant.get_history()
    if stats["document_count"] == 0 and not history:
        st.info(
            "Knowledge base is empty. Use **Load Sample Research Corpus** or upload `.pdf`, `.txt`, or `.md` files in the sidebar to begin."
        )

    for turn in history:
        _render_turn(turn)

    prompt = st.chat_input("Ask a grounded research question across your indexed documents...")
    if prompt:
        if not prompt.strip():
            st.warning("Please enter a non-empty question.")
        elif stats["document_count"] == 0:
            st.warning("Index at least one document before asking questions.")
        else:
            try:
                with st.spinner("Retrieving hybrid context and synthesizing local Ollama answer..."):
                    assistant.ask(prompt, top_k=top_k, retrieval_mode=retrieval_mode)
                st.rerun()
            except (IngestionError, ValueError, OSError, requests.RequestException, RuntimeError) as exc:
                st.error(f"Query failed: {exc}")


if __name__ == "__main__":
    run_app()
