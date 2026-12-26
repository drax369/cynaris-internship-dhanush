"""Persistent ChromaDB vector store with cosine distance, Ollama embeddings, CRUD, and duplicate guards."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb
from chromadb.api.shared_system_client import SharedSystemClient
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from W5D1.src.ollama_client import OllamaClient


class OllamaNomicEmbeddings(Embeddings):
    """LangChain Embeddings adapter using local Ollama nomic-embed-text consistently."""

    def __init__(
        self,
        model: str = "nomic-embed-text",
        base_url: str = "http://127.0.0.1:11434",
        batch_size: int = 8,
    ) -> None:
        self.model = model
        self.client = OllamaClient(base_url=base_url, default_timeout=180.0)
        self.batch_size = int(batch_size)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        vectors: List[List[float]] = []
        for idx in range(0, len(texts), self.batch_size):
            batch = texts[idx : idx + self.batch_size]
            vectors.extend(self.client.embed(batch, model=self.model))
        return vectors

    def embed_query(self, text: str) -> List[float]:
        result = self.client.embed([text], model=self.model)
        return result[0]


def compute_content_hash(text: str, source: str, page_number: int) -> str:
    """Deterministic SHA-256 fingerprint preventing duplicate document/chunk ingestion."""
    payload = f"{source}|{page_number}|{text.strip()}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


class ChromaVectorStoreManager:
    """Reusable persistent ChromaDB wrapper configured for cosine similarity retrieval."""

    def __init__(
        self,
        persist_dir: Path,
        collection_name: str = "cynaris_w5_knowledge",
        embedding_function: Optional[Embeddings] = None,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.embedding_function = embedding_function or OllamaNomicEmbeddings()
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.vectorstore = Chroma(
            client=self.client,
            collection_name=self.collection_name,
            embedding_function=self.embedding_function,
            collection_metadata={"hnsw:space": "cosine"},
        )

    def close(self) -> None:
        """Stop ChromaDB Rust runtime cleanly so temp dirs and handles release on Windows."""
        try:
            self.client._system.stop()
        except Exception:
            pass
        SharedSystemClient.clear_system_cache()

    def count(self) -> int:
        return int(self.vectorstore._collection.count())

    def _existing_hashes(self) -> set[str]:
        existing = self.vectorstore._collection.get(include=["metadatas"])
        hashes: set[str] = set()
        for meta in existing.get("metadatas") or []:
            if isinstance(meta, dict) and meta.get("content_hash"):
                hashes.add(str(meta["content_hash"]))
        return hashes

    def add_documents(
        self,
        documents: List[Document],
        skip_duplicates: bool = True,
    ) -> Dict[str, Any]:
        """Insert documents with required metadata and optional SHA-256 duplicate prevention."""
        if not documents:
            return {"added": 0, "skipped_duplicates": 0, "ids": []}

        known_hashes = self._existing_hashes() if skip_duplicates else set()
        existing_ids = set(self.vectorstore._collection.get(include=[]).get("ids") or [])
        to_add_docs: List[Document] = []
        to_add_ids: List[str] = []
        skipped = 0

        for idx, doc in enumerate(documents):
            meta = dict(doc.metadata or {})
            source = str(meta.get("source", "unknown"))
            page_num = int(meta.get("page_number", 0) or 0)
            c_hash = str(meta.get("content_hash") or compute_content_hash(doc.page_content, source, page_num))
            doc_id = str(meta.get("doc_id") or c_hash)
            chunk_id = str(meta.get("chunk_id") or f"{doc_id}_{idx}")
            meta.setdefault("doc_id", doc_id)
            meta.setdefault("source", source)
            meta.setdefault("category", "general")
            meta.setdefault("page_number", page_num)
            meta.setdefault("chunk_id", chunk_id)
            meta["content_hash"] = c_hash

            if skip_duplicates and (c_hash in known_hashes or chunk_id in existing_ids):
                skipped += 1
                continue

            known_hashes.add(c_hash)
            existing_ids.add(chunk_id)
            to_add_docs.append(Document(page_content=doc.page_content, metadata=meta))
            to_add_ids.append(chunk_id)

        if to_add_docs:
            self.vectorstore.add_documents(documents=to_add_docs, ids=to_add_ids)

        return {"added": len(to_add_docs), "skipped_duplicates": skipped, "ids": to_add_ids}

    def upsert_document(self, chunk_id: str, text: str, metadata: Dict[str, Any]) -> None:
        """Update an existing chunk cleanly or insert if new."""
        meta = dict(metadata)
        meta["chunk_id"] = chunk_id
        meta["content_hash"] = compute_content_hash(
            text, str(meta.get("source", "unknown")), int(meta.get("page_number", 0) or 0)
        )
        embedding = self.embedding_function.embed_query(text)
        self.vectorstore._collection.upsert(
            ids=[chunk_id],
            embeddings=[embedding],
            documents=[text],
            metadatas=[meta],
        )

    def delete_documents(self, ids: List[str]) -> int:
        """Delete document chunks by ID and return count removed."""
        if not ids:
            return 0
        existing = set(self.vectorstore._collection.get(ids=ids, include=[]).get("ids") or [])
        if existing:
            self.vectorstore._collection.delete(ids=list(existing))
        return len(existing)

    def inspect_collection(self) -> Dict[str, Any]:
        """Return collection count, HNSW distance space, and distinct source/category profile."""
        data = self.vectorstore._collection.get(include=["metadatas", "embeddings"])
        metas = data.get("metadatas") or []
        embeds = data.get("embeddings")
        sources = sorted({str(m.get("source", "")) for m in metas if isinstance(m, dict) and m.get("source")})
        categories = sorted({str(m.get("category", "")) for m in metas if isinstance(m, dict) and m.get("category")})
        embed_dim = len(embeds[0]) if embeds is not None and len(embeds) > 0 else 0
        col_meta = self.vectorstore._collection.metadata or {}
        return {
            "collection_name": self.collection_name,
            "persist_dir": str(self.persist_dir),
            "count": len(metas),
            "distance_space": col_meta.get("hnsw:space", "unknown"),
            "embedding_dimension": int(embed_dim),
            "sources": sources,
            "categories": categories,
        }

    def similarity_search(
        self,
        query: str,
        top_k: int = 3,
        where: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Query collection and return ranked results with cosine distance and cosine similarity."""
        if not query or not query.strip():
            raise ValueError("Search query must not be empty.")
        if int(top_k) <= 0:
            raise ValueError("top_k must be positive.")
        current_count = self.count()
        if current_count == 0:
            return []

        k = min(int(top_k), current_count)
        pairs = self.vectorstore.similarity_search_with_score(
            query=query.strip(),
            k=k,
            filter=where,
        )
        ranked: List[Dict[str, Any]] = []
        for rank_idx, (doc, distance) in enumerate(pairs, start=1):
            dist_val = float(distance)
            sim_val = round(1.0 - dist_val, 4)
            ranked.append(
                {
                    "rank": rank_idx,
                    "cosine_distance": round(dist_val, 4),
                    "cosine_similarity": sim_val,
                    "text": doc.page_content,
                    "metadata": dict(doc.metadata or {}),
                }
            )
        return ranked
