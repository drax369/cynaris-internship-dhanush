"""Persistent ChromaDB vector store + SHA-256 document manifest + Ollama embeddings."""

from __future__ import annotations

import contextlib
import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import chromadb
import requests
from chromadb.api.client import SharedSystemClient

from W8D5.src.config import W8D5Settings
from W8D5.src.ingestion import DocumentChunk, IngestedDocument

EmbedFn = Callable[[list[str]], list[list[float]]]


class OllamaEmbedder:
    """Local Ollama HTTP embedding client using /api/embed with /api/embeddings fallback."""

    def __init__(self, base_url: str, model: str, timeout_s: float = 60.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s

    def __call__(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            resp = requests.post(
                f"{self.base_url}/api/embed",
                json={"model": self.model, "input": texts},
                timeout=self.timeout_s,
            )
            if resp.status_code == 200:
                payload = resp.json()
                embeddings = payload.get("embeddings")
                if isinstance(embeddings, list) and len(embeddings) == len(texts):
                    return [[float(x) for x in vec] for vec in embeddings]
        except requests.RequestException:
            pass

        # Fallback per-item endpoint for older Ollama servers.
        vectors: list[list[float]] = []
        for text in texts:
            r = requests.post(
                f"{self.base_url}/api/embeddings",
                json={"model": self.model, "prompt": text},
                timeout=self.timeout_s,
            )
            r.raise_for_status()
            vectors.append([float(x) for x in r.json()["embedding"]])
        return vectors


class PersistentKnowledgeStore:
    """Persistent ChromaDB vector collection paired with a JSON document manifest."""

    def __init__(
        self,
        persist_dir: Path,
        settings: W8D5Settings,
        *,
        embed_fn: EmbedFn | None = None,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.settings = settings
        self.embed_fn: EmbedFn = embed_fn or OllamaEmbedder(
            base_url=settings.ollama_base_url,
            model=settings.embed_model,
            timeout_s=settings.ollama_timeout_s,
        )
        self.manifest_path = self.persist_dir / "kb_manifest.json"
        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=settings.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._manifest: dict[str, dict[str, Any]] = self._load_manifest()

    def _load_manifest(self) -> dict[str, dict[str, Any]]:
        if not self.manifest_path.exists():
            return {}
        raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        return dict(raw.get("documents", {}))

    def _save_manifest(self) -> None:
        payload = {"version": 1, "documents": self._manifest}
        self.manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def has_sha256(self, sha256: str) -> dict[str, Any] | None:
        """Return existing manifest entry if a document with identical SHA-256 is already indexed."""
        for doc in self._manifest.values():
            if doc["sha256"] == sha256:
                return doc
        return None

    def upsert_document(self, doc: IngestedDocument) -> dict[str, Any]:
        """Store new document chunks or skip cleanly when SHA-256 matches an existing doc."""
        existing = self.has_sha256(doc.sha256)
        if existing is not None:
            return {
                "doc_id": existing["doc_id"],
                "source": existing["source"],
                "chunks_added": 0,
                "duplicate_skipped": True,
                "sha256": doc.sha256,
            }

        chunks: list[DocumentChunk] = doc.chunks
        texts = [c.text for c in chunks]
        embeddings = self.embed_fn(texts)
        ids = [c.chunk_id for c in chunks]
        metadatas = [c.to_metadata() for c in chunks]

        self._collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        self._manifest[doc.doc_id] = {
            "doc_id": doc.doc_id,
            "source": doc.source,
            "file_type": doc.file_type,
            "sha256": doc.sha256,
            "size_bytes": doc.size_bytes,
            "chunk_count": len(chunks),
            "indexed_at": datetime.now(UTC).isoformat(),
        }
        self._save_manifest()
        return {
            "doc_id": doc.doc_id,
            "source": doc.source,
            "chunks_added": len(chunks),
            "duplicate_skipped": False,
            "sha256": doc.sha256,
        }

    def query_dense(self, question: str, *, top_k: int = 5) -> list[dict[str, Any]]:
        """Run dense cosine similarity search and convert distance -> similarity in [0, 1]."""
        count = self._collection.count()
        if count == 0:
            return []
        n_results = min(top_k, count)
        q_vec = self.embed_fn([question])[0]
        raw = self._collection.query(
            query_embeddings=[q_vec],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )
        ids = raw.get("ids", [[]])[0]
        docs = raw.get("documents", [[]])[0]
        metas = raw.get("metadatas", [[]])[0]
        dists = raw.get("distances", [[]])[0]

        results: list[dict[str, Any]] = []
        for cid, text, meta, dist in zip(ids, docs, metas, dists):
            similarity = max(0.0, 1.0 - float(dist))
            results.append(
                {
                    "chunk_id": cid,
                    "doc_id": str(meta.get("doc_id", "")),
                    "source": str(meta.get("source", "unknown")),
                    "file_type": str(meta.get("file_type", "txt")),
                    "page_or_section": str(meta.get("page_or_section", "")),
                    "chunk_index": int(meta.get("chunk_index", 0)),
                    "content_hash": str(meta.get("content_hash", "")),
                    "text": text,
                    "dense_similarity": round(similarity, 6),
                }
            )
        results.sort(key=lambda item: (-item["dense_similarity"], item["chunk_id"]))
        return results

    def list_documents(self) -> list[dict[str, Any]]:
        """Return indexed documents sorted cleanly by source filename."""
        return sorted(self._manifest.values(), key=lambda d: (d["source"].lower(), d["doc_id"]))

    def delete_document(self, doc_id: str) -> bool:
        """Delete all chunks for doc_id from ChromaDB and remove from manifest."""
        if doc_id not in self._manifest:
            return False
        self._collection.delete(where={"doc_id": doc_id})
        del self._manifest[doc_id]
        self._save_manifest()
        return True

    def total_chunks(self) -> int:
        return int(self._collection.count())

    def close(self) -> None:
        """Release underlying SQLite/Chroma file locks cleanly (important on Windows)."""
        with contextlib.suppress(RuntimeError, OSError, AttributeError):
            self._client._system.stop()
        with contextlib.suppress(RuntimeError, OSError, AttributeError):
            SharedSystemClient.clear_system_cache()
