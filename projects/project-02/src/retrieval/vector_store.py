"""Persistent ChromaDB vector store component using EmbeddingModel."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api.models.Collection import Collection
from chromadb.errors import NotFoundError
from langchain_core.documents import Document

from src.ingestion.embedding_model import EmbeddingModel

DEFAULT_PERSIST_DIRECTORY = Path("chroma_db")
DEFAULT_COLLECTION_NAME = "rag_documents"


def _sanitize_metadata(metadata: dict[str, Any] | None, fallback_id: str) -> dict[str, str | int | float | bool]:
    """Normalize metadata values to ChromaDB-supported primitive types."""
    sanitized: dict[str, str | int | float | bool] = {}
    if metadata:
        for key, value in metadata.items():
            key_str = str(key)
            if value is None:
                continue
            if isinstance(value, bool):
                sanitized[key_str] = value
            elif isinstance(value, (str, int, float)):
                sanitized[key_str] = value
            elif isinstance(value, Path):
                sanitized[key_str] = str(value)
            else:
                sanitized[key_str] = str(value)

    if not sanitized:
        # ChromaDB rejects empty metadata dicts; attach fallback identifier when none provided.
        sanitized["chunk_id"] = fallback_id
    return sanitized


def _build_chunk_id(document: Document) -> str:
    """Build a deterministic SHA-256 ID from chunk content and identity metadata."""
    metadata = document.metadata or {}
    payload = {
        "source": str(metadata.get("source", "")),
        "page": metadata.get("page", ""),
        "chunk_index": metadata.get("chunk_index", ""),
        "page_content": document.page_content,
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class VectorStore:
    """Persistent ChromaDB vector store backed by an ``EmbeddingModel`` instance.

    Collections are configured with cosine distance (``hnsw:space = "cosine"``)
    and ``embedding_function=None`` so all document and query vectors are computed
    explicitly through the supplied ``EmbeddingModel``.
    """

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        persist_directory: str | Path = DEFAULT_PERSIST_DIRECTORY,
    ) -> None:
        """Initialize a persistent ChromaDB client and collection.

        Args:
            embedding_model: Initialized ``EmbeddingModel`` (or compatible object
                providing ``embed_documents`` and ``embed_query``).
            collection_name: Name of the ChromaDB collection.
            persist_directory: Filesystem directory for persistent ChromaDB storage.
                Defaults to ``chroma_db``.

        Raises:
            ValueError: If ``embedding_model``, ``collection_name``, or
                ``persist_directory`` is invalid.
        """
        if embedding_model is None or not (
            hasattr(embedding_model, "embed_documents")
            and hasattr(embedding_model, "embed_query")
        ):
            raise ValueError(
                "embedding_model must provide embed_documents and embed_query methods."
            )
        if not isinstance(collection_name, str) or not collection_name.strip():
            raise ValueError(f"collection_name must be a non-empty string, got {collection_name!r}.")
        if not isinstance(persist_directory, (str, Path)) or not str(persist_directory).strip():
            raise ValueError(
                f"persist_directory must be a non-empty path or string, got {persist_directory!r}."
            )

        self.embedding_model = embedding_model
        self.collection_name = collection_name.strip()
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)

        self._client = chromadb.PersistentClient(path=str(self.persist_directory))
        self._collection: Collection | None = self._get_or_create_collection()

    def _get_or_create_collection(self) -> Collection:
        """Fetch or create the ChromaDB collection configured for cosine similarity."""
        collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,
        )
        self._collection = collection
        return collection

    def add_documents(self, documents: list[Document]) -> list[str]:
        """Embed and upsert LangChain ``Document`` chunks into the ChromaDB collection.

        Generates deterministic chunk IDs based on ``source``, ``page``,
        ``chunk_index``, and ``page_content`` so re-adding identical chunks updates
        existing entries instead of creating duplicates.

        Args:
            documents: Non-empty list of LangChain ``Document`` objects with
                non-empty ``page_content``.

        Returns:
            List of stable chunk IDs stored in ChromaDB.

        Raises:
            ValueError: If ``documents`` is empty, not a list, or contains invalid
                or empty documents.
        """
        if not isinstance(documents, list) or not documents:
            raise ValueError("documents must be a non-empty list of LangChain Documents.")

        deduped_records: dict[str, tuple[str, dict[str, str | int | float | bool]]] = {}
        for idx, doc in enumerate(documents):
            if not isinstance(doc, Document):
                raise ValueError(f"documents[{idx}] must be a LangChain Document instance.")
            if not isinstance(doc.page_content, str) or not doc.page_content.strip():
                raise ValueError(f"documents[{idx}].page_content must be a non-empty string.")

            chunk_id = _build_chunk_id(doc)
            metadata = _sanitize_metadata(doc.metadata, fallback_id=chunk_id)
            deduped_records[chunk_id] = (doc.page_content, metadata)

        ids = list(deduped_records.keys())
        texts = [record[0] for record in deduped_records.values()]
        metadatas = [record[1] for record in deduped_records.values()]
        embeddings = self.embedding_model.embed_documents(texts)

        collection = self._collection or self._get_or_create_collection()
        collection.upsert(
            ids=ids,
            embeddings=embeddings,
            metadatas=metadatas,
            documents=texts,
        )
        return ids

    def similarity_search(self, query: str, k: int = 3) -> list[Document]:
        """Search the collection for the top-k most similar document chunks.

        Args:
            query: Non-empty search query string.
            k: Maximum number of matching chunks to return. Must be positive.

        Returns:
            Ordered list of matching LangChain ``Document`` objects with metadata.
            Returns ``[]`` if the collection is empty or does not exist.

        Raises:
            ValueError: If ``query`` is empty/invalid or ``k`` is not a positive integer.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise ValueError(f"k must be a positive integer, got {k!r}.")

        count = self.get_collection_count()
        if count == 0:
            return []

        query_embedding = self.embedding_model.embed_query(query)
        collection = self._collection or self._get_or_create_collection()
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(k, count),
            include=["documents", "metadatas", "distances"],
        )

        docs_batch = results.get("documents") or [[]]
        metas_batch = results.get("metadatas") or [[]]
        documents: list[Document] = []

        for text, metadata in zip(docs_batch[0], metas_batch[0]):
            if text is None:
                continue
            documents.append(
                Document(
                    page_content=text,
                    metadata=dict(metadata) if metadata else {},
                )
            )
        return documents

    def get_collection_count(self) -> int:
        """Return the number of chunks currently stored in the collection."""
        try:
            collection = self._client.get_collection(
                name=self.collection_name,
                embedding_function=None,
            )
        except NotFoundError:
            self._collection = None
            return 0
        self._collection = collection
        return int(collection.count())

    def delete_collection(self) -> None:
        """Delete the ChromaDB collection from persistent storage if it exists."""
        try:
            self._client.delete_collection(name=self.collection_name)
        except NotFoundError:
            pass
        finally:
            self._collection = None
