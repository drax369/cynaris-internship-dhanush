"""W4D3 Section 4: Baseline RAG Pipeline using LangChain, ChromaDB & local Ollama."""

from __future__ import annotations

import shutil
import socket
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import numpy as np
from chromadb.api.shared_system_client import SharedSystemClient
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sklearn.feature_extraction.text import HashingVectorizer


class LocalDeterministicEmbeddings(Embeddings):
    """Offline-capable LangChain Embeddings using normalized unigram+bigram hashed projections."""

    def __init__(self, n_features: int = 384) -> None:
        self.vectorizer = HashingVectorizer(
            n_features=n_features,
            ngram_range=(1, 2),
            alternate_sign=False,
            norm="l2",
        )

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        mat = self.vectorizer.transform(texts).toarray().astype(np.float32)
        return mat.tolist()

    def embed_query(self, text: str) -> List[float]:
        vec = self.vectorizer.transform([text]).toarray().astype(np.float32)[0]
        return vec.tolist()


def is_ollama_reachable(base_url: str = "http://127.0.0.1:11434", timeout_sec: float = 1.0) -> bool:
    """Check whether the local Ollama HTTP daemon is reachable without failing inside offline sandboxes."""
    parsed = urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 11434
    try:
        with socket.create_connection((host, port), timeout=timeout_sec):
            return True
    except OSError:
        return False


def load_metric_corpus(docs_paths: List[Path]) -> List[Document]:
    """Read local Markdown documents into LangChain Document objects preserving source paths."""
    documents: List[Document] = []
    for p in docs_paths:
        path = Path(p)
        if not path.exists():
            raise FileNotFoundError(f"RAG corpus document missing: {path}")
        content = path.read_text(encoding="utf-8")
        if content.strip():
            documents.append(Document(page_content=content, metadata={"source": path.name}))
    if not documents:
        raise ValueError("No non-empty documents found for RAG ingestion.")
    return documents


def chunk_documents(
    documents: List[Document],
    chunk_size: int = 450,
    chunk_overlap: int = 75,
) -> List[Document]:
    """Split documents cleanly via LangChain RecursiveCharacterTextSplitter."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", " "],
    )
    chunks = splitter.split_documents(documents)
    if not chunks:
        raise ValueError("Chunking produced zero text chunks.")
    return chunks


def release_chroma_client(vectorstore: Chroma) -> None:
    """Stop Chroma's Rust bindings and clear SharedSystemClient cache cleanly."""
    try:
        vectorstore._client._system.stop()
    except Exception:
        pass
    SharedSystemClient.clear_system_cache()


def build_and_persist_chroma(
    chunks: List[Document],
    persist_dir: Path,
    collection_name: str = "w4d3_choose_right_metrics",
    reset_existing: bool = True,
) -> Dict[str, Any]:
    """Embed chunks and persist to ChromaDB, then verify reload from disk in a fresh client."""
    persist_path = Path(persist_dir)
    if reset_existing and persist_path.exists():
        shutil.rmtree(persist_path, ignore_errors=True)
    persist_path.mkdir(parents=True, exist_ok=True)

    embeddings = LocalDeterministicEmbeddings(n_features=384)
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory=str(persist_path),
        collection_metadata={"hnsw:space": "cosine"},
    )
    stored_count = int(vectorstore._collection.count())

    # Explicitly release initial handle and clear Chroma cache before reopening from disk
    release_chroma_client(vectorstore)
    del vectorstore

    reloaded = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(persist_path),
    )
    reloaded_count = int(reloaded._collection.count())
    if reloaded_count != stored_count or reloaded_count == 0:
        raise RuntimeError(
            f"ChromaDB persistence mismatch: initial={stored_count}, reloaded={reloaded_count}"
        )
    return {
        "vectorstore": reloaded,
        "collection_name": collection_name,
        "persist_directory": str(persist_path),
        "chunk_count_stored": stored_count,
        "chunk_count_reloaded": reloaded_count,
    }


def _extractive_grounded_answer(query: str, docs: List[Document]) -> str:
    """Deterministic fallback answer strictly quoting top retrieved ChromaDB chunks."""
    snippets = []
    for idx, d in enumerate(docs, start=1):
        src = d.metadata.get("source", "unknown")
        excerpt = " ".join(d.page_content.strip().splitlines()[:4])
        snippets.append(f"[{idx}] ({src}) {excerpt}")
    return (
        f"Grounded extractive summary for '{query}' (Ollama unreachable in sandbox):\n"
        + "\n".join(snippets)
    )


def query_rag_pipeline(
    vectorstore: Chroma,
    query: str,
    top_k: int = 3,
    ollama_model: str = "llama3.2:latest",
    ollama_base_url: str = "http://127.0.0.1:11434",
    use_ollama_if_available: bool = True,
) -> Dict[str, Any]:
    """Perform baseline single-query ChromaDB retrieval and grounded response generation."""
    if not query.strip():
        raise ValueError("Query cannot be empty.")

    retrieved_with_scores = vectorstore.similarity_search_with_score(query, k=top_k)
    retrieved_docs = [doc for doc, _ in retrieved_with_scores]
    if not retrieved_docs:
        raise RuntimeError("Retriever returned zero chunks from ChromaDB.")

    context_block = "\n\n---\n\n".join(
        f"Source: {d.metadata.get('source', 'unknown')}\n{d.page_content}"
        for d in retrieved_docs
    )

    generation_mode = "extractive_offline_fallback"
    answer: str

    if use_ollama_if_available and is_ollama_reachable(ollama_base_url):
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are an AI/ML evaluation assistant. Answer concisely using ONLY the provided context and cite the source filenames.",
                ),
                ("human", "Context:\n{context}\n\nQuestion: {question}"),
            ]
        )
        llm = ChatOllama(
            model=ollama_model,
            base_url=ollama_base_url,
            temperature=0.0,
            num_predict=250,
            client_kwargs={"timeout": 60.0},
        )
        chain = prompt | llm | StrOutputParser()
        try:
            answer = chain.invoke({"context": context_block, "question": query}).strip()
            generation_mode = f"ollama_live:{ollama_model}"
        except Exception:
            answer = _extractive_grounded_answer(query, retrieved_docs)
            generation_mode = "extractive_offline_fallback"
    else:
        answer = _extractive_grounded_answer(query, retrieved_docs)

    return {
        "query": query,
        "top_k": top_k,
        "generation_mode": generation_mode,
        "retrieved_sources": [d.metadata.get("source", "unknown") for d in retrieved_docs],
        "cosine_similarities": [round(1.0 - float(dist), 4) for _, dist in retrieved_with_scores],
        "retrieved_chunks": [d.page_content for d in retrieved_docs],
        "answer": answer,
    }


def run_rag_smoke_test(
    corpus_paths: List[Path],
    persist_dir: Path,
    ollama_model: str = "llama3.2:latest",
    use_ollama_if_available: bool = True,
) -> Dict[str, Any]:
    """End-to-end W4D3 RAG smoke test: ingest -> chunk -> Chroma persist/reload -> query -> respond."""
    docs = load_metric_corpus(corpus_paths)
    chunks = chunk_documents(docs, chunk_size=450, chunk_overlap=75)
    store_info = build_and_persist_chroma(chunks, persist_dir=persist_dir)
    vectorstore = store_info["vectorstore"]

    sample_queries = [
        "Why was ROC-AUC chosen as the optimization metric instead of accuracy alone?",
        "How did the W4D2 RandomForest holdout performance compare to W3D4 LogisticRegression?",
    ]
    query_outputs = [
        query_rag_pipeline(
            vectorstore,
            q,
            top_k=3,
            ollama_model=ollama_model,
            use_ollama_if_available=use_ollama_if_available,
        )
        for q in sample_queries
    ]

    release_chroma_client(vectorstore)

    return {
        "documents_ingested": len(docs),
        "chunks_created": len(chunks),
        "chunk_count_stored": store_info["chunk_count_stored"],
        "chunk_count_reloaded": store_info["chunk_count_reloaded"],
        "persist_directory": store_info["persist_directory"],
        "embedding_backend": "LocalDeterministicEmbeddings(384-d HashingVectorizer l2)",
        "queries": query_outputs,
    }
