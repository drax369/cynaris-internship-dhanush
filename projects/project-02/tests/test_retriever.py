"""Unit tests for src.retrieval.retriever using mocked embeddings and temp ChromaDB."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from langchain_core.documents import Document

from src.retrieval.retriever import Retriever
from src.retrieval.vector_store import VectorStore


class _MockEmbeddingModel:
    """Deterministic keyword-projection embedding mock (no model downloads)."""

    _KEYWORDS = ("chroma", "langchain", "retrieval", "embedding", "pdf", "python")

    def _encode_one(self, text: str) -> list[float]:
        lowered = text.lower()
        vec = [1.0 if kw in lowered else 0.0 for kw in self._KEYWORDS]
        vec.append(0.1)
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode_one(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._encode_one(text)


def _sample_documents() -> list[Document]:
    return [
        Document(
            page_content="ChromaDB supports cosine similarity retrieval over stored embeddings.",
            metadata={"source": "docs/chroma.pdf", "file_type": "pdf", "page": 1, "chunk_index": 0},
        ),
        Document(
            page_content="LangChain document loaders parse PDF and TXT files into Documents.",
            metadata={"source": "docs/loaders.txt", "file_type": "txt", "chunk_index": 0},
        ),
        Document(
            page_content="Python virtual environments keep project dependencies isolated.",
            metadata={"source": "docs/python.txt", "file_type": "txt", "chunk_index": 1},
        ),
    ]


def _make_store(tmp_path: Path, name: str = "retriever_test") -> VectorStore:
    return VectorStore(
        embedding_model=_MockEmbeddingModel(),  # type: ignore[arg-type]
        collection_name=name,
        persist_directory=tmp_path / "chroma_db",
    )


def test_retriever_initialization_validation(tmp_path: Path) -> None:
    """Retriever accepts a valid VectorStore and rejects invalid stores."""
    store = _make_store(tmp_path, "init_test")
    retriever = Retriever(store)
    assert retriever.vector_store is store

    with pytest.raises(ValueError, match="vector_store"):
        Retriever(None)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="vector_store"):
        Retriever(object())  # type: ignore[arg-type]


def test_retrieve_returns_relevant_documents_and_preserves_metadata(tmp_path: Path) -> None:
    """retrieve delegates to VectorStore and preserves Document content and metadata."""
    store = _make_store(tmp_path, "search_test")
    store.add_documents(_sample_documents())
    retriever = Retriever(store)

    results = retriever.retrieve("How does ChromaDB retrieval work?", k=2)

    assert len(results) == 2
    assert all(isinstance(doc, Document) for doc in results)
    assert "ChromaDB" in results[0].page_content
    assert results[0].metadata == {
        "source": "docs/chroma.pdf",
        "file_type": "pdf",
        "page": 1,
        "chunk_index": 0,
    }


def test_retrieve_respects_k_limit_and_delegates(tmp_path: Path) -> None:
    """retrieve honors k=1, default k=3, and k exceeding collection size."""
    store = _make_store(tmp_path, "k_limit_test")
    store.add_documents(_sample_documents())
    retriever = Retriever(store)

    assert len(retriever.retrieve("Python dependencies", k=1)) == 1
    assert len(retriever.retrieve("LangChain PDF")) == 3
    assert len(retriever.retrieve("LangChain PDF", k=10)) == 3


def test_retrieve_handles_empty_and_deleted_collections_gracefully(tmp_path: Path) -> None:
    """retrieve returns [] on an empty or deleted collection without raising."""
    store = _make_store(tmp_path, "empty_collection_test")
    retriever = Retriever(store)

    assert retriever.retrieve("Any query") == []

    store.add_documents(_sample_documents())
    store.delete_collection()
    assert retriever.retrieve("ChromaDB") == []


@pytest.mark.parametrize("bad_query", ["", "   ", "\n\t", None, 42])
def test_retrieve_invalid_query_raises_value_error(tmp_path: Path, bad_query: object) -> None:
    """Empty, whitespace, or non-string queries raise ValueError."""
    retriever = Retriever(_make_store(tmp_path, "bad_query_test"))
    with pytest.raises(ValueError, match="query"):
        retriever.retrieve(bad_query)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_k", [0, -1, -3, True, False, "3", 1.5])
def test_retrieve_invalid_k_raises_value_error(tmp_path: Path, bad_k: object) -> None:
    """Non-positive or non-integer k values raise ValueError."""
    retriever = Retriever(_make_store(tmp_path, "bad_k_test"))
    with pytest.raises(ValueError, match="k"):
        retriever.retrieve("valid query", k=bad_k)  # type: ignore[arg-type]
