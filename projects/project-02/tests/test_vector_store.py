"""Unit tests for src.retrieval.vector_store using mocked embeddings."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from langchain_core.documents import Document

from src.retrieval.vector_store import VectorStore


class _MockEmbeddingModel:
    """Deterministic keyword-projection embedding mock (no model downloads)."""

    _KEYWORDS = ("chroma", "langchain", "groq", "embedding", "pdf", "python")

    def _encode_one(self, text: str) -> list[float]:
        lowered = text.lower()
        vec = [1.0 if kw in lowered else 0.0 for kw in self._KEYWORDS]
        # Ensure non-zero vector even when no keyword matches.
        vec.append(0.1)
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not isinstance(texts, list) or not texts:
            raise ValueError("texts must be a non-empty list.")
        return [self._encode_one(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("query must be a non-empty string.")
        return self._encode_one(text)


def _sample_documents() -> list[Document]:
    return [
        Document(
            page_content="ChromaDB persists dense vector embeddings for retrieval.",
            metadata={"source": "docs/chroma.pdf", "file_type": "pdf", "page": 0, "chunk_index": 0},
        ),
        Document(
            page_content="LangChain text splitters divide documents into overlapping chunks.",
            metadata={"source": "docs/langchain.txt", "file_type": "txt", "chunk_index": 0},
        ),
        Document(
            page_content="Groq inference accelerates LLM answer generation.",
            metadata={"source": "docs/groq.pdf", "file_type": "pdf", "page": 2, "chunk_index": 1},
        ),
    ]


def test_collection_initialization_and_persistence(tmp_path: Path) -> None:
    """VectorStore creates a persistent ChromaDB directory and empty collection."""
    persist_dir = tmp_path / "chroma_store"
    store = VectorStore(
        embedding_model=_MockEmbeddingModel(),  # type: ignore[arg-type]
        collection_name="test_init",
        persist_directory=persist_dir,
    )

    assert persist_dir.exists()
    assert store.collection_name == "test_init"
    assert store.get_collection_count() == 0


def test_add_documents_and_collection_count(tmp_path: Path) -> None:
    """Adding documents persists records and updates collection count."""
    persist_dir = tmp_path / "chroma_store"
    docs = _sample_documents()

    store = VectorStore(
        embedding_model=_MockEmbeddingModel(),  # type: ignore[arg-type]
        collection_name="test_add",
        persist_directory=persist_dir,
    )
    ids = store.add_documents(docs)

    assert len(ids) == 3
    assert len(set(ids)) == 3
    assert store.get_collection_count() == 3

    # Re-opening against the same persist_directory retains stored records.
    reopened = VectorStore(
        embedding_model=_MockEmbeddingModel(),  # type: ignore[arg-type]
        collection_name="test_add",
        persist_directory=persist_dir,
    )
    assert reopened.get_collection_count() == 3


def test_similarity_search_and_metadata_preservation(tmp_path: Path) -> None:
    """similarity_search returns matching LangChain Documents with preserved metadata."""
    store = VectorStore(
        embedding_model=_MockEmbeddingModel(),  # type: ignore[arg-type]
        collection_name="test_search",
        persist_directory=tmp_path / "chroma_store",
    )
    store.add_documents(_sample_documents())

    results = store.similarity_search("How does ChromaDB store vector embeddings?", k=2)

    assert len(results) == 2
    assert all(isinstance(doc, Document) for doc in results)
    top_doc = results[0]
    assert "ChromaDB" in top_doc.page_content
    assert top_doc.metadata["source"] == "docs/chroma.pdf"
    assert top_doc.metadata["page"] == 0
    assert top_doc.metadata["chunk_index"] == 0


def test_stable_ids_prevent_duplicate_insertions(tmp_path: Path) -> None:
    """Re-adding identical chunks uses stable IDs and avoids duplicate rows."""
    store = VectorStore(
        embedding_model=_MockEmbeddingModel(),  # type: ignore[arg-type]
        collection_name="test_dedup",
        persist_directory=tmp_path / "chroma_store",
    )
    docs = _sample_documents()

    first_ids = store.add_documents(docs)
    second_ids = store.add_documents(docs)

    assert first_ids == second_ids
    assert store.get_collection_count() == 3

    # Duplicate entries within a single batch also do not duplicate records.
    batch_ids = store.add_documents([docs[0], docs[0]])
    assert batch_ids == [first_ids[0]]
    assert store.get_collection_count() == 3


@pytest.mark.parametrize("bad_query", ["", "   ", "\n\t", None, 123])
def test_invalid_query_raises_value_error(tmp_path: Path, bad_query: object) -> None:
    """Invalid or empty search queries raise ValueError."""
    store = VectorStore(
        embedding_model=_MockEmbeddingModel(),  # type: ignore[arg-type]
        collection_name="test_bad_query",
        persist_directory=tmp_path / "chroma_store",
    )
    with pytest.raises(ValueError, match="query"):
        store.similarity_search(bad_query)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_k", [0, -1, -5, True, False, "2"])
def test_invalid_k_raises_value_error(tmp_path: Path, bad_k: object) -> None:
    """Non-positive or invalid k values raise ValueError."""
    store = VectorStore(
        embedding_model=_MockEmbeddingModel(),  # type: ignore[arg-type]
        collection_name="test_bad_k",
        persist_directory=tmp_path / "chroma_store",
    )
    with pytest.raises(ValueError, match="k"):
        store.similarity_search("valid query", k=bad_k)  # type: ignore[arg-type]


def test_empty_and_invalid_documents_raise_value_error(tmp_path: Path) -> None:
    """Empty document list or documents with blank content raise ValueError."""
    store = VectorStore(
        embedding_model=_MockEmbeddingModel(),  # type: ignore[arg-type]
        collection_name="test_empty_docs",
        persist_directory=tmp_path / "chroma_store",
    )
    with pytest.raises(ValueError, match="non-empty list"):
        store.add_documents([])

    with pytest.raises(ValueError, match="page_content"):
        store.add_documents([Document(page_content="   ", metadata={"source": "blank.txt"})])


def test_delete_collection_removes_stored_data(tmp_path: Path) -> None:
    """delete_collection removes the collection and resets count to zero."""
    store = VectorStore(
        embedding_model=_MockEmbeddingModel(),  # type: ignore[arg-type]
        collection_name="test_delete",
        persist_directory=tmp_path / "chroma_store",
    )
    store.add_documents(_sample_documents())
    assert store.get_collection_count() == 3

    store.delete_collection()
    assert store.get_collection_count() == 0
    assert store.similarity_search("ChromaDB", k=2) == []

    # Deleting again is a safe no-op.
    store.delete_collection()
