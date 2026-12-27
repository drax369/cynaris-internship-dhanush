"""End-to-end LocalResearchAssistant orchestrator coordinating ingestion, hybrid RAG, and UI exports."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests

from W8D5.src.bm25_retriever import PersistentBM25Index
from W8D5.src.config import (
    DEFAULT_CHROMA_DIR,
    DEFAULT_SAMPLE_DOCS_DIR,
    W8D5Settings,
    get_logger,
)
from W8D5.src.generator import GenerateFn, GroundedGenerator
from W8D5.src.hybrid_retriever import HybridRetriever
from W8D5.src.ingestion import SUPPORTED_EXTENSIONS, IngestionError, ingest_document
from W8D5.src.sample_corpus import ensure_sample_corpus_files
from W8D5.src.vector_store import EmbedFn, PersistentKnowledgeStore

logger = get_logger("w8d5.assistant")


class LocalResearchAssistant:
    """Persistent local AI research assistant backed by ChromaDB, Okapi BM25, and Ollama."""

    def __init__(
        self,
        persist_dir: Path | None = None,
        settings: W8D5Settings | None = None,
        *,
        embed_fn: EmbedFn | None = None,
        generate_fn: GenerateFn | None = None,
    ) -> None:
        self.settings = settings or W8D5Settings()
        self.persist_dir = Path(persist_dir or DEFAULT_CHROMA_DIR)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir = self.persist_dir / "_staging_uploads"
        self.uploads_dir.mkdir(parents=True, exist_ok=True)

        self.vector_store = PersistentKnowledgeStore(
            persist_dir=self.persist_dir,
            settings=self.settings,
            embed_fn=embed_fn,
        )
        self.bm25_index = PersistentBM25Index(index_path=self.persist_dir / "bm25_index.json")
        self.retriever = HybridRetriever(
            vector_store=self.vector_store,
            bm25_index=self.bm25_index,
            settings=self.settings,
        )
        self.generator = GroundedGenerator(settings=self.settings, generate_fn=generate_fn)
        self._history: list[dict[str, Any]] = []

    def ingest_file(self, path: Path) -> dict[str, Any]:
        """Parse and index a local PDF, TXT, or Markdown file across Chroma + BM25."""
        doc = ingest_document(
            Path(path),
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            max_upload_mb=self.settings.max_upload_mb,
        )
        result = self.vector_store.upsert_document(doc)
        if not result["duplicate_skipped"]:
            self.bm25_index.add_chunks(doc.chunks)
        return result

    def ingest_uploaded_bytes(self, filename: str, payload: bytes) -> dict[str, Any]:
        """Safely validate and ingest uploaded bytes using sanitized single-segment filename."""
        safe_name = Path(filename).name
        if not safe_name or safe_name in {".", ".."}:
            raise IngestionError("Invalid upload filename.")
        ext = Path(safe_name).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise IngestionError(f"Unsupported upload extension '{ext}'. Allowed: .pdf, .txt, .md")
        if len(payload) == 0:
            raise IngestionError(f"Uploaded file '{safe_name}' is empty (0 bytes).")
        if len(payload) > self.settings.max_upload_mb * 1024 * 1024:
            raise IngestionError(f"Uploaded file '{safe_name}' exceeds {self.settings.max_upload_mb} MB.")

        staged = self.uploads_dir / safe_name
        try:
            staged.write_bytes(payload)
            return self.ingest_file(staged)
        finally:
            if staged.exists():
                staged.unlink()

    def ingest_sample_corpus(self, sample_dir: Path | None = None) -> list[dict[str, Any]]:
        """Generate (if needed) and ingest all 3 curated sample research documents."""
        paths = ensure_sample_corpus_files(sample_dir or DEFAULT_SAMPLE_DOCS_DIR)
        return [self.ingest_file(p) for p in paths]

    def ask(
        self,
        question: str,
        *,
        top_k: int | None = None,
        retrieval_mode: str = "hybrid",
    ) -> dict[str, Any]:
        """Retrieve hybrid passages, run security & abstention checks, and generate grounded reply."""
        cleaned_q = question.strip()
        if not cleaned_q:
            raise ValueError("Question cannot be empty or whitespace only.")

        t0 = time.perf_counter()
        passages = self.retriever.retrieve(
            cleaned_q,
            top_k=top_k or self.settings.top_k,
            mode=retrieval_mode,
        )
        gen_result = self.generator.generate(
            cleaned_q,
            passages,
            history=self._history,
            retrieval_mode=retrieval_mode,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        turn = {
            "timestamp": datetime.now(UTC).isoformat(),
            "question": cleaned_q,
            "answer": gen_result["answer"],
            "abstained": gen_result["abstained"],
            "citations": gen_result["citations"],
            "security_warnings": gen_result["security_warnings"],
            "retrieval_mode": retrieval_mode,
            "latency_ms": latency_ms,
            "top_dense_similarity": max((p["dense_similarity"] for p in passages), default=0.0),
            "top_rrf_score": max((p["rrf_score"] for p in passages), default=0.0),
            "evidence_passages": passages,
        }
        self._history.append(turn)
        return turn

    def list_documents(self) -> list[dict[str, Any]]:
        return self.vector_store.list_documents()

    def delete_document(self, doc_id: str) -> bool:
        deleted = self.vector_store.delete_document(doc_id)
        if deleted:
            self.bm25_index.remove_by_doc_id(doc_id)
        return deleted

    def get_kb_stats(self) -> dict[str, Any]:
        docs = self.list_documents()
        return {
            "document_count": len(docs),
            "chroma_chunks": self.vector_store.total_chunks(),
            "bm25_chunks": self.bm25_index.chunk_count,
            "history_turns": len(self._history),
            "chat_model": self.settings.chat_model,
            "embed_model": self.settings.embed_model,
            "persist_dir": str(self.persist_dir),
        }

    def get_history(self) -> list[dict[str, Any]]:
        return list(self._history)

    def clear_history(self) -> None:
        self._history.clear()

    def export_conversation_json(self) -> str:
        payload = {
            "exported_at": datetime.now(UTC).isoformat(),
            "kb_stats": self.get_kb_stats(),
            "turns": self._history,
        }
        return json.dumps(payload, indent=2)

    def export_conversation_markdown(self) -> str:
        lines = [
            "# Local AI Research Assistant — Conversation Export",
            "",
            f"- **Exported At:** {datetime.now(UTC).isoformat()}",
            f"- **Model:** `{self.settings.chat_model}` | **Embeddings:** `{self.settings.embed_model}`",
            f"- **Indexed Documents:** {len(self.list_documents())}",
            "",
        ]
        for idx, turn in enumerate(self._history, start=1):
            lines.extend([
                f"## Turn {idx}: {turn['question']}",
                f"- **Mode:** `{turn['retrieval_mode']}` | **Abstained:** `{turn['abstained']}` | **Latency:** `{turn['latency_ms']} ms`",
                "",
                turn["answer"],
                "",
                "**Citations:** " + (", ".join(turn["citations"]) if turn["citations"] else "None"),
                "",
            ])
        return "\n".join(lines)

    def check_ollama_health(self) -> dict[str, Any]:
        """Inspect local Ollama daemon availability without failing if offline."""
        try:
            resp = requests.get(f"{self.settings.ollama_base_url.rstrip('/')}/api/tags", timeout=3.0)
            resp.raise_for_status()
            models = [m.get("name", "") for m in resp.json().get("models", [])]
            return {
                "reachable": True,
                "models": models,
                "chat_model_ready": any(self.settings.chat_model in m for m in models),
                "embed_model_ready": any(self.settings.embed_model in m for m in models),
            }
        except requests.RequestException as exc:
            return {"reachable": False, "error": str(exc), "models": []}

    def close(self) -> None:
        self.vector_store.close()
