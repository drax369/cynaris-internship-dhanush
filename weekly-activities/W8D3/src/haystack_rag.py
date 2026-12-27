"""Haystack 3.6 PDF indexing, BM25 vs Dense retrieval, and grounded Ollama Reader pipeline."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from W8D3.src.config import W8D3Settings, configure_haystack_env, get_logger

configure_haystack_env()

from haystack import Document, Pipeline
from haystack.components.builders import ChatPromptBuilder
from haystack.components.converters import PyPDFToDocument
from haystack.components.preprocessors import DocumentSplitter
from haystack.components.retrievers.in_memory import (
    InMemoryBM25Retriever,
    InMemoryEmbeddingRetriever,
)
from haystack.components.writers import DocumentWriter
from haystack.dataclasses import ChatMessage
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack.document_stores.types import DuplicatePolicy
from haystack_integrations.components.embedders.ollama import (
    OllamaDocumentEmbedder,
    OllamaTextEmbedder,
)
from haystack_integrations.components.generators.ollama import OllamaChatGenerator

logger = get_logger("w8d3.haystack_rag")

READER_SYSTEM_PROMPT = (
    "You are a grounded technical QA Reader. Answer strictly using the retrieved context chunks below.\n"
    "Include exact numeric parameters and error codes present in the passages, cite source PDF names, and reply "
    "'Insufficient evidence in retrieved context.' if the answer is absent."
)

READER_USER_TEMPLATE = """Retrieved PDF passages:
{% for doc in documents %}
[{{ loop.index }}] source={{ doc.meta.get('source_name', 'unknown.pdf') }} | score={{ "%.4f"|format(doc.score or 0.0) }}
{{ doc.content }}
{% endfor %}

Question: {{ query }}

Answer concisely based only on the retrieved passages above."""


def resolve_source_name(doc: Document) -> str:
    """Resolve normalized PDF filename from Haystack Document metadata."""
    for key in ("source_name", "file_path", "source"):
        val = doc.meta.get(key)
        if val:
            return Path(str(val)).name
    return "unknown.pdf"


@dataclass
class HaystackRetrievalService:
    """Side-by-side Haystack BM25 vs Dense retrieval and grounded Reader service."""

    settings: W8D3Settings
    doc_embedder: Any | None = None
    text_embedder: Any | None = None
    chat_generator: Any | None = None

    def __post_init__(self) -> None:
        self.bm25_store = InMemoryDocumentStore()
        self.dense_store = InMemoryDocumentStore(embedding_similarity_function="cosine")
        self.indexed_files: list[str] = []
        self.chunk_count: int = 0
        self.bm25_index_ms: float = 0.0
        self.dense_index_ms: float = 0.0

        self._doc_embedder = self.doc_embedder or OllamaDocumentEmbedder(
            model=self.settings.embed_model,
            url=self.settings.ollama_url,
            timeout=180.0,
            keep_alive="5m",
            progress_bar=False,
        )
        self._text_embedder = self.text_embedder or OllamaTextEmbedder(
            model=self.settings.embed_model,
            url=self.settings.ollama_url,
            timeout=180.0,
            keep_alive="5m",
        )
        self._generator = self.chat_generator or OllamaChatGenerator(
            model=self.settings.chat_model,
            url=self.settings.ollama_url,
            timeout=180.0,
            keep_alive="5m",
            generation_kwargs={"temperature": 0.0, "num_ctx": 4096},
        )

        # Construct persistent single-owner Haystack Pipelines cleanly in __post_init__
        self._bm25_index_pipe = Pipeline()
        self._bm25_index_pipe.add_component(
            "writer", DocumentWriter(document_store=self.bm25_store, policy=DuplicatePolicy.OVERWRITE)
        )

        self._dense_index_pipe = Pipeline()
        self._dense_index_pipe.add_component("embedder", self._doc_embedder)
        self._dense_index_pipe.add_component(
            "writer", DocumentWriter(document_store=self.dense_store, policy=DuplicatePolicy.OVERWRITE)
        )
        self._dense_index_pipe.connect("embedder.documents", "writer.documents")

        self._bm25_query_pipe = Pipeline()
        self._bm25_query_pipe.add_component("retriever", InMemoryBM25Retriever(document_store=self.bm25_store))

        self._dense_query_pipe = Pipeline()
        self._dense_query_pipe.add_component("text_embedder", self._text_embedder)
        self._dense_query_pipe.add_component("retriever", InMemoryEmbeddingRetriever(document_store=self.dense_store))
        self._dense_query_pipe.connect("text_embedder.embedding", "retriever.query_embedding")

    def _convert_and_split(self, pdf_paths: list[Path]) -> list[Document]:
        valid_paths = [Path(p) for p in pdf_paths if Path(p).exists() and Path(p).suffix.lower() == ".pdf"]
        if not valid_paths:
            raise FileNotFoundError("No valid PDF files provided for Haystack ingestion.")

        prep_pipe = Pipeline()
        prep_pipe.add_component("converter", PyPDFToDocument())
        prep_pipe.add_component(
            "splitter",
            DocumentSplitter(
                split_by="word",
                split_length=self.settings.split_length,
                split_overlap=self.settings.split_overlap,
            ),
        )
        prep_pipe.connect("converter.documents", "splitter.documents")
        raw_out = prep_pipe.run({"converter": {"sources": valid_paths}})
        raw_docs: list[Document] = raw_out["splitter"]["documents"]

        normalized: list[Document] = []
        for idx, doc in enumerate(raw_docs):
            src_name = resolve_source_name(doc)
            meta = dict(doc.meta)
            meta["source_name"] = src_name
            meta["chunk_index"] = idx
            chunk_id = f"{Path(src_name).stem}__c{idx:03d}"
            meta["chunk_id"] = chunk_id
            text = " ".join((doc.content or "").split())
            if text:
                normalized.append(Document(id=chunk_id, content=text, meta=meta))
        return normalized

    def index_pdfs(self, pdf_paths: list[Path]) -> dict[str, Any]:
        """Convert 5 PDFs into overlapping word chunks and index into BM25 and Dense stores."""
        chunks = self._convert_and_split(pdf_paths)
        if not chunks:
            raise RuntimeError("PDF splitting produced zero non-empty text chunks.")

        existing_bm25 = [d.id for d in self.bm25_store.filter_documents()]
        if existing_bm25:
            self.bm25_store.delete_documents(existing_bm25)
        existing_dense = [d.id for d in self.dense_store.filter_documents()]
        if existing_dense:
            self.dense_store.delete_documents(existing_dense)

        # BM25 DocumentWriter
        t0_bm25 = time.perf_counter()
        self._bm25_index_pipe.run({"writer": {"documents": list(chunks)}})
        self.bm25_index_ms = round((time.perf_counter() - t0_bm25) * 1000.0, 2)

        # Dense OllamaDocumentEmbedder -> DocumentWriter
        t0_dense = time.perf_counter()
        self._dense_index_pipe.run({"embedder": {"documents": list(chunks)}})
        self.dense_index_ms = round((time.perf_counter() - t0_dense) * 1000.0, 2)

        self.indexed_files = sorted({resolve_source_name(c) for c in chunks})
        self.chunk_count = len(chunks)
        logger.info(
            "Indexed %d files (%d chunks): BM25=%.2f ms, Dense=%.2f ms",
            len(self.indexed_files),
            self.chunk_count,
            self.bm25_index_ms,
            self.dense_index_ms,
        )
        return self.get_index_status()

    def get_index_status(self) -> dict[str, Any]:
        """Return current DocumentStore counts and retrieval backend config."""
        return {
            "indexed_pdf_count": len(self.indexed_files),
            "indexed_files": self.indexed_files,
            "chunk_count": self.chunk_count,
            "bm25_store_count": self.bm25_store.count_documents(),
            "dense_store_count": self.dense_store.count_documents(),
            "bm25_index_ms": self.bm25_index_ms,
            "dense_index_ms": self.dense_index_ms,
            "split_length_words": self.settings.split_length,
            "split_overlap_words": self.settings.split_overlap,
            "embed_model": self.settings.embed_model,
            "chat_model": self.settings.chat_model,
        }

    def retrieve(self, query: str, method: str = "bm25", top_k: int | None = None) -> tuple[list[Document], float]:
        """Retrieve ranked Document chunks using either BM25Retriever or EmbeddingRetriever."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Query string cannot be empty.")
        method_norm = method.strip().lower()
        if method_norm not in {"bm25", "dense"}:
            raise ValueError(f"Unsupported retrieval method '{method}'. Expected 'bm25' or 'dense'.")
        if self.chunk_count == 0:
            raise RuntimeError("No documents indexed. Call index_pdfs() first.")

        k = top_k if top_k is not None else self.settings.top_k
        if k < 1:
            raise ValueError("top_k must be at least 1.")

        t0 = time.perf_counter()
        if method_norm == "bm25":
            out = self._bm25_query_pipe.run({"retriever": {"query": cleaned, "top_k": k}})
            docs = out["retriever"]["documents"]
        else:
            out = self._dense_query_pipe.run({"text_embedder": {"text": cleaned}, "retriever": {"top_k": k}})
            docs = out["retriever"]["documents"]
        retrieval_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return docs, retrieval_ms

    def read_and_answer(self, query: str, documents: list[Document]) -> tuple[str, float]:
        """Run Haystack ChatPromptBuilder + OllamaChatGenerator Reader stage cleanly."""
        builder = ChatPromptBuilder(
            template=[
                ChatMessage.from_system(READER_SYSTEM_PROMPT),
                ChatMessage.from_user(READER_USER_TEMPLATE),
            ],
            required_variables=["query", "documents"],
        )
        t0 = time.perf_counter()
        prompt_out = builder.run(query=query.strip(), documents=documents)
        gen_out = self._generator.run(messages=prompt_out["prompt"])
        generation_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        replies = gen_out.get("replies") or []
        answer = replies[0].text.strip() if replies and hasattr(replies[0], "text") else str(replies[0]).strip() if replies else "Insufficient evidence in retrieved context."
        return answer, generation_ms

    def query(self, query: str, method: str = "bm25", top_k: int | None = None) -> dict[str, Any]:
        """Execute full Retrieve -> Read pipeline and return structured citations, scores, and timings."""
        docs, retrieval_ms = self.retrieve(query=query, method=method, top_k=top_k)
        answer, generation_ms = self.read_and_answer(query=query, documents=docs)
        passages = [
            {
                "rank": rank,
                "doc_id": doc.id,
                "source": resolve_source_name(doc),
                "score": round(float(doc.score or 0.0), 4),
                "content": doc.content or "",
            }
            for rank, doc in enumerate(docs, start=1)
        ]
        return {
            "query": query.strip(),
            "method": method.strip().lower(),
            "top_k": top_k if top_k is not None else self.settings.top_k,
            "answer": answer,
            "retrieval_ms": retrieval_ms,
            "generation_ms": generation_ms,
            "retrieved_passages": passages,
        }
