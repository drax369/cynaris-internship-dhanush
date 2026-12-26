"""Polished Streamlit Document Chatbot UI integrating LangChain, ChromaDB, Memory, and Ollama Tools."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile

_DAY_DIR = Path(__file__).resolve().parents[1]
_WEEKLY_DIR = _DAY_DIR.parent
for _p in (str(_DAY_DIR), str(_WEEKLY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, str(_p))

import streamlit as st

from W6D1.src.llm_config import build_chat_ollama, is_ollama_online
from W6D5.src.chatbot import DocumentChatbotService, prepare_default_w6d5_pdfs


def _inject_custom_styles() -> None:
    st.markdown(
        """
        <style>
        .w6-hero {
            padding: 1.1rem 1.4rem;
            border-radius: 12px;
            background: linear-gradient(120deg, #0f172a 0%, #1e3a8a 60%, #1d4ed8 100%);
            color: #f8fafc;
            margin-bottom: 1rem;
            border: 1px solid rgba(148, 163, 184, 0.25);
        }
        .w6-hero h1 { margin: 0; font-size: 1.55rem; font-weight: 700; }
        .w6-hero p { margin: 0.35rem 0 0 0; font-size: 0.92rem; color: #dbeafe; }
        .w6-badge-row { display: flex; gap: 0.55rem; margin-top: 0.65rem; flex-wrap: wrap; }
        .w6-badge {
            background: rgba(255, 255, 255, 0.14);
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            color: #eff6ff;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _get_bot(model_name: str) -> DocumentChatbotService:
    if "w6d5_bot" not in st.session_state:
        st.session_state["w6d5_bot"] = DocumentChatbotService(
            persist_dir=_DAY_DIR / "data" / "chroma_store",
            collection_name="cynaris_w6d5_chatbot",
            model_name=model_name,
        )
    elif st.session_state["w6d5_bot"].model_name != model_name:
        st.session_state["w6d5_bot"].model_name = model_name
        st.session_state["w6d5_bot"].llm = build_chat_ollama(model=model_name, temperature=0.1, num_predict=260)

    if "w6d5_messages" not in st.session_state:
        st.session_state["w6d5_messages"] = []
    return st.session_state["w6d5_bot"]


def main_ui() -> None:
    st.set_page_config(
        page_title="Cynaris W6 - Integrated Document Chatbot",
        page_icon="📚",
        layout="wide",
    )
    _inject_custom_styles()

    ollama_ready = is_ollama_online()
    st.markdown(
        f"""
        <div class="w6-hero">
            <h1>Cynaris W6 - Document Chatbot (LangChain + ChromaDB + Ollama)</h1>
            <p>Grounded multi-PDF Q&A with conversational follow-up memory, cosine source citations, and tool-calling agent support.</p>
            <div class="w6-badge-row">
                <span class="w6-badge">Ollama: {"Online" if ollama_ready else "Offline"}</span>
                <span class="w6-badge">Vector Store: ChromaDB (Cosine)</span>
                <span class="w6-badge">Embeddings: nomic-embed-text</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Chatbot Settings")
        model_choice = st.selectbox("Local Model", ["llama3.2:3b", "qwen2.5:3b"], index=0)
        mode_choice = st.radio(
            "Assistant Mode",
            ["Grounded Document Q&A (RAG + Memory)", "Two-Tool Agent (Calculator & Web Stub)"],
            index=0,
        )
        top_k = st.slider("Top-K Chunks", min_value=1, max_value=6, value=3)
        min_sim = st.slider("Minimum Cosine Similarity", min_value=0.0, max_value=0.85, value=0.35, step=0.05)

        bot = _get_bot(model_choice)

        st.divider()
        st.header("Knowledge Base (PDF Upload)")
        if st.button("Load Reference Week 6 PDF", width="stretch"):
            if not ollama_ready:
                st.error("Cannot generate embeddings because Ollama service is offline.")
            else:
                with st.spinner("Chunking and indexing reference PDF..."):
                    pdfs = prepare_default_w6d5_pdfs(_DAY_DIR / "data" / "raw")
                    res = bot.ingest_pdfs(pdfs, category="w6_reference")
                st.success(f"Added {res['total_added']} chunks (skipped {res['total_skipped']} duplicates).")

        uploaded = st.file_uploader("Upload PDF files", type=["pdf"], accept_multiple_files=True)
        if uploaded and st.button("Ingest Uploaded PDFs", width="stretch"):
            if not ollama_ready:
                st.error("Cannot ingest PDFs while Ollama service is offline.")
            else:
                paths = []
                with tempfile.TemporaryDirectory() as tmpdir:
                    for uf in uploaded:
                        dest = Path(tmpdir) / uf.name
                        dest.write_bytes(uf.getvalue())
                        paths.append(dest)
                    with st.spinner("Parsing PDFs and building ChromaDB embeddings..."):
                        res = bot.ingest_pdfs(paths, category="user_upload")
                for err in res["errors"]:
                    st.error(err)
                if res["total_added"] or res["total_skipped"]:
                    st.info(f"Ingested {res['total_added']} chunks (skipped {res['total_skipped']} duplicates).")

        info = bot.collection_info()
        m1, m2 = st.columns(2)
        m1.metric("Chunks", info["count"])
        m2.metric("Memory Turns", bot.memory.turn_count("ui_session"))
        if info["sources"]:
            st.caption("Indexed Sources: " + ", ".join(info["sources"]))

        if st.button("Clear Conversation History", width="stretch"):
            bot.reset_memory("ui_session")
            st.session_state["w6d5_messages"] = []
            st.success("Conversation memory cleared.")

    if not ollama_ready:
        st.warning("Local Ollama daemon is not responding on 127.0.0.1:11434. Start Ollama to run queries or embeddings.")

    if info["count"] == 0 and mode_choice.startswith("Grounded"):
        st.info("No PDF chunks indexed yet. Click **Load Reference Week 6 PDF** or upload a PDF in the sidebar to begin.")

    if not st.session_state["w6d5_messages"]:
        st.caption("Suggested prompt: *'Which chunk_size and similarity floor are used in the Week 6 guide?'*")

    for msg in st.session_state["w6d5_messages"]:
        with st.chat_message("user"):
            st.write(msg["question"])
        with st.chat_message("assistant"):
            st.write(msg["answer"])
            if msg.get("citations"):
                with st.expander(f"Source Citations ({len(msg['citations'])} chunks)"):
                    for c, chunk in zip(msg["citations"], msg.get("retrieved_chunks", [])):
                        st.markdown(
                            f"**{c['source']}** | p.`{c['page_number']}` | `{c['chunk_id']}` | Similarity `{c['cosine_similarity']}`"
                        )
                        st.code(chunk["text"], language="text")

    prompt = st.chat_input("Ask a question about your PDFs or invoke a tool task...")
    if prompt:
        with st.chat_message("user"):
            st.write(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Processing via LangChain + Ollama..."):
                if mode_choice.startswith("Grounded"):
                    res = bot.ask_document(
                        prompt,
                        session_id="ui_session",
                        top_k=top_k,
                        min_similarity=min_sim,
                    )
                    if res.get("error"):
                        st.error(res["answer"])
                    elif res.get("grounded_refusal"):
                        st.warning(res["answer"])
                    else:
                        st.write(res["answer"])
                    st.caption(
                        f"Retrieval: `{res['retrieval_latency_ms']} ms` | LLM: `{res['inference_latency_ms']} ms` | Memory Turns: `{res['session_turns']}`"
                    )
                    if res.get("retrieved_chunks"):
                        with st.expander(f"Source Citations ({len(res['retrieved_chunks'])} chunks)"):
                            for c, chunk in zip(res["citations"], res["retrieved_chunks"]):
                                st.markdown(
                                    f"**{c['source']}** | p.`{c['page_number']}` | `{c['chunk_id']}` | Similarity `{c['cosine_similarity']}`"
                                )
                                st.code(chunk["text"], language="text")
                else:
                    res = bot.ask_agent(prompt)
                    st.write(res["answer"])
                    if res.get("tools_invoked"):
                        with st.expander("Agent Tool Trace"):
                            st.json(res["steps"])
            st.session_state["w6d5_messages"].append(res)


if __name__ == "__main__":
    main_ui()
