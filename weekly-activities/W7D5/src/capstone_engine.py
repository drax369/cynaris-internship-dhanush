"""W7D5 Multi-Document RAG Capstone Engine unifying Haystack, ChromaDB, LlamaIndex, LangGraph, and Ollama."""

from __future__ import annotations

from dataclasses import dataclass, field
import io
from pathlib import Path
import time
from typing import Any, Callable, TypedDict

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, StateGraph
from pypdf import PdfReader

from W7_shared.chroma_helpers import (
    close_chroma_client,
    get_or_create_cosine_collection,
    open_persistent_client,
    sha256_text,
)
from W7_shared.corpus import ensure_shared_pdf_corpus
from W7_shared.ollama_client import (
    DEFAULT_CHAT_MODEL,
    DEFAULT_EMBED_MODEL,
    DEFAULT_OLLAMA_URL,
    GenerationParams,
    OllamaAPIClient,
    configure_haystack_runtime,
)

configure_haystack_runtime()

from haystack import Document as HaystackDocument
from haystack.components.retrievers.in_memory import InMemoryBM25Retriever
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack.document_stores.types import DuplicatePolicy


ABSTENTION_TEXT = "Insufficient evidence in retrieved context."


class CapstoneGraphState(TypedDict, total=False):
    """Stateful execution payload passed across LangGraph RAG nodes."""

    question: str
    effective_query: str
    retrieval_mode: str
    top_k: int
    history: list[dict[str, str]]
    retrieved_chunks: list[dict[str, Any]]
    retrieval_ms: float
    generation_ms: float
    abstained: bool
    abstain_reason: str
    answer: str
    citations: list[dict[str, Any]]


@dataclass(frozen=True)
class DocumentInput:
    """Normalized file payload for PDF, TXT, or MD multi-document ingestion."""

    filename: str
    data: bytes


def extract_chunks_from_bytes(
    filename: str,
    raw_bytes: bytes,
    chunk_size: int = 450,
    chunk_overlap: int = 75,
) -> list[dict[str, Any]]:
    """Extract page/section text from PDF or UTF-8 text bytes into structured metadata chunks."""
    ext = Path(filename).suffix.lower()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    pages: list[tuple[int, str]] = []
    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(raw_bytes))
        for page_num, page in enumerate(reader.pages, start=1):
            txt = (page.extract_text() or "").strip()
            if txt:
                pages.append((page_num, txt))
    elif ext in {".txt", ".md", ".markdown"}:
        decoded = raw_bytes.decode("utf-8", errors="replace").strip()
        if decoded:
            pages.append((1, decoded))
    else:
        raise ValueError(f"Unsupported file type '{ext}' for '{filename}'. Supported: .pdf, .txt, .md")

    chunks: list[dict[str, Any]] = []
    file_hash = sha256_text(raw_bytes.decode("latin-1", errors="ignore"))[:12]
    for page_num, page_text in pages:
        for idx, piece in enumerate(splitter.split_text(page_text), start=1):
            clean = piece.strip()
            if not clean:
                continue
            chunk_hash = sha256_text(f"{filename}|p{page_num}|{clean}")
            chunks.append(
                {
                    "id": f"{file_hash}_p{page_num}_c{idx}_{chunk_hash[:8]}",
                    "text": clean,
                    "metadata": {
                        "source": filename,
                        "page_number": page_num,
                        "chunk_index": idx,
                        "chunk_hash": chunk_hash,
                        "file_hash": file_hash,
                    },
                }
            )
    return chunks


class CapstoneRAGService:
    """Unified Multi-Document RAG Capstone orchestrating retrieval, LangGraph routing, memory, and persistence."""

    def __init__(
        self,
        persist_dir: Path | str | None = None,
        collection_name: str = "w7d5_capstone_docs",
        chat_model: str = DEFAULT_CHAT_MODEL,
        embed_model: str = DEFAULT_EMBED_MODEL,
        ollama_url: str = DEFAULT_OLLAMA_URL,
        min_dense_similarity: float = 0.32,
        ollama_client: OllamaAPIClient | None = None,
        embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
        chat_fn: Callable[[list[dict[str, str]], str], str] | None = None,
    ) -> None:
        self.persist_dir = Path(persist_dir) if persist_dir else (Path(__file__).resolve().parents[1] / "data" / "chroma_store")
        self.collection_name = collection_name
        self.chat_model = chat_model
        self.embed_model = embed_model
        self.ollama_url = ollama_url
        self.min_dense_similarity = float(min_dense_similarity)
        self.client = ollama_client or OllamaAPIClient(base_url=ollama_url)
        self._embed_fn = embed_fn
        self._chat_fn = chat_fn

        self.chroma_client = open_persistent_client(self.persist_dir)
        self.collection = get_or_create_cosine_collection(self.chroma_client, self.collection_name)
        self.bm25_store = InMemoryDocumentStore()
        self.conversation_history: list[dict[str, str]] = []
        self._sync_bm25_from_chroma()
        self.graph = self._compile_langgraph()

    def close(self) -> None:
        """Cleanly dispose persistent ChromaDB client locks."""
        close_chroma_client(self.chroma_client)
        self.chroma_client = None

    def _compute_embeddings(self, texts: list[str]) -> list[list[float]]:
        if self._embed_fn is not None:
            return self._embed_fn(texts)
        return self.client.embed(texts, model=self.embed_model, timeout_s=180.0).embeddings

    def _sync_bm25_from_chroma(self) -> int:
        """Populate in-memory Haystack BM25 store from persisted ChromaDB chunks on startup or ingestion."""
        self.bm25_store = InMemoryDocumentStore()
        stored = self.collection.get(include=["documents", "metadatas"])
        ids = stored.get("ids") or []
        docs = stored.get("documents") or []
        metas = stored.get("metadatas") or []
        hs_docs = [
            HaystackDocument(id=str(doc_id), content=str(text), meta=dict(meta or {}))
            for doc_id, text, meta in zip(ids, docs, metas)
        ]
        if hs_docs:
            self.bm25_store.write_documents(hs_docs, policy=DuplicatePolicy.OVERWRITE)
        return len(hs_docs)

    def clear_index(self) -> None:
        """Delete and recreate the persistent collection and reset memory cleanly."""
        if self.chroma_client is not None:
            try:
                self.chroma_client.delete_collection(self.collection_name)
            except Exception:
                pass
            self.collection = get_or_create_cosine_collection(self.chroma_client, self.collection_name)
        self._sync_bm25_from_chroma()
        self.conversation_history.clear()

    def get_corpus_stats(self) -> dict[str, Any]:
        """Inspect persisted chunk counts and unique source filenames."""
        stored = self.collection.get(include=["metadatas"])
        metas = stored.get("metadatas") or []
        sources = sorted({str((m or {}).get("source", "unknown")) for m in metas})
        return {
            "total_chunks": len(metas),
            "unique_files": len(sources),
            "sources": sources,
        }

    def ingest_files(self, files: list[DocumentInput], chunk_size: int = 450, chunk_overlap: int = 75) -> dict[str, Any]:
        """Parse, deduplicate (via SHA-256 chunk_hash), embed, and persist uploaded PDF/TXT documents."""
        t0 = time.perf_counter()
        existing = self.collection.get(include=["metadatas"])
        existing_hashes = {
            str((m or {}).get("chunk_hash"))
            for m in (existing.get("metadatas") or [])
            if (m or {}).get("chunk_hash")
        }

        new_chunks: list[dict[str, Any]] = []
        skipped = 0
        seen_in_batch: set[str] = set()
        for item in files:
            extracted = extract_chunks_from_bytes(
                item.filename,
                item.data,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            for ch in extracted:
                h = ch["metadata"]["chunk_hash"]
                if h in existing_hashes or h in seen_in_batch:
                    skipped += 1
                    continue
                seen_in_batch.add(h)
                new_chunks.append(ch)

        if new_chunks:
            vectors = self._compute_embeddings([c["text"] for c in new_chunks])
            self.collection.add(
                ids=[c["id"] for c in new_chunks],
                documents=[c["text"] for c in new_chunks],
                metadatas=[c["metadata"] for c in new_chunks],
                embeddings=vectors,
            )
            self._sync_bm25_from_chroma()

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        stats = self.get_corpus_stats()
        return {
            "files_submitted": len(files),
            "added_chunks": len(new_chunks),
            "skipped_duplicates": skipped,
            "total_stored_chunks": stats["total_chunks"],
            "unique_files": stats["unique_files"],
            "ingestion_ms": elapsed_ms,
        }

    def ingest_paths(self, paths: list[Path]) -> dict[str, Any]:
        """Convenience helper ingesting local file paths cleanly."""
        inputs = [DocumentInput(filename=p.name, data=p.read_bytes()) for p in paths]
        return self.ingest_files(inputs)

    def ingest_shared_w7_pdfs(self, pdf_dir: Path | None = None) -> dict[str, Any]:
        """Load and persist the deterministic 5-PDF Week 7 corpus."""
        return self.ingest_paths(ensure_shared_pdf_corpus(pdf_dir))

    def _expand_followup_query(self, question: str, history: list[dict[str, str]]) -> str:
        """Append compact topic context from prior user turn when follow-up pronouns appear."""
        lowered = question.lower()
        deictic = ("that", "it", "those", "this", "previous", "same", "earlier", "above")
        if history and any(tok in lowered.split() for tok in deictic):
            last_user = next((h["content"] for h in reversed(history) if h.get("role") == "user"), "")
            if last_user:
                return f"{last_user} {question}".strip()
        return question

    def _retrieve_dense(self, query: str, top_k: int) -> list[dict[str, Any]]:
        count = self.collection.count()
        if count == 0:
            return []
        q_vec = self._compute_embeddings([query])[0]
        res = self.collection.query(
            query_embeddings=[q_vec],
            n_results=min(top_k, count),
            include=["documents", "metadatas", "distances"],
        )
        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        hits: list[dict[str, Any]] = []
        for doc_id, text, meta, dist in zip(ids, docs, metas, dists):
            sim = max(0.0, 1.0 - float(dist))
            m = dict(meta or {})
            hits.append(
                {
                    "chunk_id": str(doc_id),
                    "source": str(m.get("source", "unknown")),
                    "page_number": int(m.get("page_number", 1)),
                    "dense_similarity": round(sim, 4),
                    "bm25_score": 0.0,
                    "score": round(sim, 4),
                    "text": str(text),
                }
            )
        return hits

    def _retrieve_bm25(self, query: str, top_k: int) -> list[dict[str, Any]]:
        if self.bm25_store.count_documents() == 0:
            return []
        retriever = InMemoryBM25Retriever(document_store=self.bm25_store, top_k=top_k)
        docs = retriever.run(query=query, top_k=top_k)["documents"]
        hits: list[dict[str, Any]] = []
        for doc in docs:
            m = dict(doc.meta or {})
            bm_score = round(float(doc.score or 0.0), 4)
            hits.append(
                {
                    "chunk_id": str(doc.id),
                    "source": str(m.get("source", "unknown")),
                    "page_number": int(m.get("page_number", 1)),
                    "dense_similarity": 0.0,
                    "bm25_score": bm_score,
                    "score": bm_score,
                    "text": str(doc.content),
                }
            )
        return hits

    def retrieve(self, query: str, mode: str = "hybrid", top_k: int = 3) -> list[dict[str, Any]]:
        """Execute dense Chroma, Haystack BM25, or Reciprocal Rank Fusion (`rrf_k=60`) hybrid retrieval."""
        if mode == "dense":
            return self._retrieve_dense(query, top_k)
        if mode == "bm25":
            return self._retrieve_bm25(query, top_k)
        if mode == "hybrid":
            dense_hits = self._retrieve_dense(query, max(top_k * 2, 5))
            bm25_hits = self._retrieve_bm25(query, max(top_k * 2, 5))
            rrf_k = 60
            merged: dict[str, dict[str, Any]] = {}
            for rank, item in enumerate(dense_hits, start=1):
                entry = merged.setdefault(item["chunk_id"], dict(item))
                entry["dense_similarity"] = item["dense_similarity"]
                entry["rrf_score"] = entry.get("rrf_score", 0.0) + 1.0 / (rrf_k + rank)
            for rank, item in enumerate(bm25_hits, start=1):
                entry = merged.setdefault(item["chunk_id"], dict(item))
                entry["bm25_score"] = item["bm25_score"]
                entry["rrf_score"] = entry.get("rrf_score", 0.0) + 1.0 / (rrf_k + rank)
            ranked = sorted(merged.values(), key=lambda x: (x.get("rrf_score", 0.0), x.get("dense_similarity", 0.0)), reverse=True)
            for item in ranked:
                item["score"] = round(float(item.get("rrf_score", 0.0)), 5)
            return ranked[:top_k]
        raise ValueError(f"Unsupported retrieval mode: {mode!r}. Expected 'hybrid', 'dense', or 'bm25'.")

    def _compile_langgraph(self):
        """Build stateful LangGraph orchestration connecting retrieval, evidence gate, abstention, and generation."""

        def retrieve_node(state: CapstoneGraphState) -> CapstoneGraphState:
            q = state["question"]
            eff = self._expand_followup_query(q, state.get("history", []))
            t0 = time.perf_counter()
            chunks = self.retrieve(eff, mode=state.get("retrieval_mode", "hybrid"), top_k=int(state.get("top_k", 3)))
            ret_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {"effective_query": eff, "retrieved_chunks": chunks, "retrieval_ms": ret_ms}

        def route_evidence(state: CapstoneGraphState) -> str:
            chunks = state.get("retrieved_chunks", [])
            if not chunks:
                return "abstain"
            mode = state.get("retrieval_mode", "hybrid")
            max_dense = max(float(c.get("dense_similarity", 0.0)) for c in chunks)
            if mode in {"dense", "hybrid"} and max_dense < self.min_dense_similarity:
                return "abstain"
            return "generate"

        def abstain_node(state: CapstoneGraphState) -> CapstoneGraphState:
            chunks = state.get("retrieved_chunks", [])
            reason = (
                "No chunks indexed in ChromaDB store."
                if not chunks
                else f"Top dense cosine similarity below floor ({self.min_dense_similarity:.2f})."
            )
            return {
                "abstained": True,
                "abstain_reason": reason,
                "generation_ms": 0.0,
                "answer": ABSTENTION_TEXT,
                "citations": chunks,
            }

        def generate_node(state: CapstoneGraphState) -> CapstoneGraphState:
            chunks = state.get("retrieved_chunks", [])
            context_blocks = "\n\n".join(
                f"[Source: {c['source']}, p.{c['page_number']}, chunk:{c['chunk_id']}]\n{c['text']}"
                for c in chunks
            )
            system_msg = (
                "You are the Cynaris Week 7 Multi-Document RAG Assistant. Answer using ONLY the retrieved "
                "context blocks below. Always cite claims using [Source: <filename>, p.<page>, chunk:<chunk_id>]. "
                f"If the supplied passages do not explicitly support the answer, respond ONLY with: '{ABSTENTION_TEXT}'"
            )
            messages: list[dict[str, str]] = [{"role": "system", "content": system_msg}]
            for turn in state.get("history", [])[-4:]:
                messages.append({"role": turn["role"], "content": turn["content"]})
            messages.append(
                {
                    "role": "user",
                    "content": f"Retrieved context:\n{context_blocks}\n\nQuestion: {state['question']}",
                }
            )
            t0 = time.perf_counter()
            if self._chat_fn is not None:
                answer = self._chat_fn(messages, self.chat_model)
            else:
                res = self.client.chat(
                    messages,
                    params=GenerationParams(model=self.chat_model, temperature=0.1, num_predict=280, seed=42),
                )
                answer = res.response
            gen_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            abstained = ABSTENTION_TEXT.lower() in answer.lower()
            return {
                "abstained": abstained,
                "abstain_reason": "LLM grounded abstention." if abstained else "",
                "generation_ms": gen_ms,
                "answer": answer.strip(),
                "citations": chunks,
            }

        builder: StateGraph = StateGraph(CapstoneGraphState)
        builder.add_node("retrieve", retrieve_node)
        builder.add_node("abstain", abstain_node)
        builder.add_node("generate", generate_node)
        builder.set_entry_point("retrieve")
        builder.add_conditional_edges(
            "retrieve",
            route_evidence,
            {"abstain": "abstain", "generate": "generate"},
        )
        builder.add_edge("abstain", END)
        builder.add_edge("generate", END)
        return builder.compile()

    def ask(
        self,
        question: str,
        retrieval_mode: str = "hybrid",
        top_k: int = 3,
        model: str | None = None,
    ) -> dict[str, Any]:
        """Run one conversational RAG turn through the LangGraph state machine and update memory."""
        if model:
            self.chat_model = model
        clean_q = question.strip()
        if not clean_q:
            raise ValueError("Question must not be empty.")

        final_state = self.graph.invoke(
            {
                "question": clean_q,
                "retrieval_mode": retrieval_mode,
                "top_k": top_k,
                "history": list(self.conversation_history),
            }
        )
        answer = str(final_state.get("answer", ABSTENTION_TEXT))
        self.conversation_history.append({"role": "user", "content": clean_q})
        self.conversation_history.append({"role": "assistant", "content": answer})
        chunks = list(final_state.get("citations", []))
        return {
            "question": clean_q,
            "effective_query": final_state.get("effective_query", clean_q),
            "retrieval_mode": retrieval_mode,
            "model": self.chat_model,
            "answer": answer,
            "abstained": bool(final_state.get("abstained", False)),
            "abstain_reason": final_state.get("abstain_reason", ""),
            "retrieval_ms": float(final_state.get("retrieval_ms", 0.0)),
            "generation_ms": float(final_state.get("generation_ms", 0.0)),
            "citations": chunks,
            "contexts": [c["text"] for c in chunks],
        }

    def llamaindex_chroma_summary(self) -> dict[str, Any]:
        """Inspect the shared persistent Chroma store cleanly via LlamaIndex ChromaVectorStore."""
        from llama_index.vector_stores.chroma import ChromaVectorStore

        vs = ChromaVectorStore(chroma_collection=self.collection)
        return {
            "collection_name": self.collection_name,
            "persisted_vectors": self.collection.count(),
            "vector_store_class": type(vs).__name__,
        }
