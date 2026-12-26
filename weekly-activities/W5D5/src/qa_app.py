"""Streamlit UI for W5D5 Local Document Q&A Bot powered by Ollama + ChromaDB."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile

_DAY_DIR = Path(__file__).resolve().parents[1]
_WEEKLY_DIR = _DAY_DIR.parent
for _p in (str(_DAY_DIR), str(_WEEKLY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import streamlit as st

from W5D5.src.rag_pipeline import LocalDocumentQABot, ensure_default_w5d5_corpus


def init_bot() -> LocalDocumentQABot:
    """Cache one persistent LocalDocumentQABot instance inside Streamlit session state."""
    if "qa_bot" not in st.session_state:
        persist_dir = _DAY_DIR / "data" / "chroma_store"
        st.session_state["qa_bot"] = LocalDocumentQABot(
            persist_dir=persist_dir,
            collection_name="cynaris_w5d5_qa",
            default_model="llama3.2:3b",
        )
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []
    return st.session_state["qa_bot"]


def main_ui() -> None:
    """Render Streamlit document upload, collection inspector, and grounded Q&A workspace."""
    st.set_page_config(page_title="Cynaris W5 Local Document Q&A Bot", layout="wide")
    st.title("Cynaris W5 — Local Document Q&A Bot (Ollama + ChromaDB)")
    st.caption("100% local PDF ingestion, cosine vector retrieval, source citations, and prompt-injection defense.")

    bot = init_bot()

    with st.sidebar:
        st.header("Runtime & Retrieval Controls")
        ollama_ok = bot.ollama.is_available(timeout=1.5)
        if ollama_ok:
            st.success("Ollama Service: Online (127.0.0.1:11434)")
        else:
            st.error("Ollama Service: Offline — start Ollama to embed & generate.")

        model_choice = st.selectbox("Local Model", ["llama3.2:3b", "qwen2.5:3b"], index=0)
        top_k = st.slider("Top-K Chunks", min_value=1, max_value=8, value=3)
        min_sim = st.slider("Minimum Cosine Similarity", min_value=0.0, max_value=0.90, value=0.35, step=0.05)
        temp = st.slider("Temperature", min_value=0.0, max_value=1.0, value=0.1, step=0.05)

        st.divider()
        st.header("Document Ingestion")
        if st.button("Load Default Week 5 Sample PDFs"):
            with st.spinner("Ingesting reference PDFs..."):
                pdfs = ensure_default_w5d5_corpus(_DAY_DIR)
                res = bot.ingest_pdfs(pdfs, category="w5_reference")
            st.info(f"Added: {res['total_added']} chunks | Skipped duplicates: {res['total_skipped']}")

        uploaded = st.file_uploader("Upload PDF file(s)", type=["pdf"], accept_multiple_files=True)
        if uploaded and st.button("Ingest Uploaded PDFs"):
            saved_paths = []
            with tempfile.TemporaryDirectory() as tmpdir:
                for uf in uploaded:
                    dest = Path(tmpdir) / uf.name
                    dest.write_bytes(uf.getvalue())
                    saved_paths.append(dest)
                with st.spinner("Extracting, chunking, and embedding PDFs..."):
                    ingest_res = bot.ingest_pdfs(saved_paths, category="user_upload")
            if ingest_res["errors"]:
                for err in ingest_res["errors"]:
                    st.error(err)
            st.success(
                f"Ingested {ingest_res['total_added']} chunks (skipped {ingest_res['total_skipped']} duplicates)."
            )

        st.divider()
        status = bot.collection_status()
        st.subheader("Collection Status")
        st.json(
            {
                "collection": status["collection_name"],
                "chunks": status["count"],
                "distance_space": status["distance_space"],
                "sources": status["sources"],
            }
        )

    for turn in st.session_state["chat_history"]:
        with st.chat_message("user"):
            st.write(turn["question"])
        with st.chat_message("assistant"):
            st.write(turn["answer"])
            st.caption(
                f"Model: `{turn['model']}` | Retrieval: `{turn['retrieval_latency_ms']} ms` | "
                f"LLM: `{turn['inference_latency_ms']} ms` | Refusal: `{turn['grounded_refusal']}`"
            )
            if turn["citations"]:
                with st.expander(f"Retrieved Sources ({len(turn['retrieved_chunks'])} chunks)"):
                    for c, chunk in zip(turn["citations"], turn["retrieved_chunks"]):
                        st.markdown(
                            f"**{c['source']}** — Page `{c['page_number']}`, Chunk `{c['chunk_id']}` "
                            f"(Cosine Similarity: `{c['cosine_similarity']}`)"
                        )
                        st.code(chunk["text"], language="text")

    prompt = st.chat_input("Ask a question grounded in your ingested PDFs...")
    if prompt:
        with st.chat_message("user"):
            st.write(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Searching ChromaDB and querying local Ollama..."):
                result = bot.ask(
                    question=prompt,
                    model=model_choice,
                    top_k=top_k,
                    min_similarity=min_sim,
                    temperature=temp,
                    chat_history=st.session_state["chat_history"],
                )
            if result.error:
                st.error(result.answer)
            elif result.grounded_refusal:
                st.warning(result.answer)
            else:
                st.write(result.answer)

            st.caption(
                f"Model: `{result.model}` | Retrieval: `{result.retrieval_latency_ms} ms` | "
                f"LLM: `{result.inference_latency_ms} ms` | Tokens: `{result.prompt_tokens}+{result.completion_tokens}`"
            )
            if result.retrieved_chunks:
                with st.expander(f"Retrieved Sources ({len(result.retrieved_chunks)} chunks)"):
                    for c, chunk in zip(result.citations, result.retrieved_chunks):
                        st.markdown(
                            f"**{c['source']}** — Page `{c['page_number']}`, Chunk `{c['chunk_id']}` "
                            f"(Cosine Similarity: `{c['cosine_similarity']}`)"
                        )
                        st.code(chunk["text"], language="text")
            st.session_state["chat_history"].append(result.to_dict())


if __name__ == "__main__":
    main_ui()
