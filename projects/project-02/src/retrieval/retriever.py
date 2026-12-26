"""Semantic retrieval service delegating vector search to VectorStore."""

from __future__ import annotations

from langchain_core.documents import Document

from src.retrieval.vector_store import VectorStore


class Retriever:
    """High-level semantic retriever backed by a persistent ``VectorStore``."""

    def __init__(self, vector_store: VectorStore) -> None:
        """Initialize the retriever with an existing ``VectorStore`` instance.

        Args:
            vector_store: Initialized :class:`VectorStore` (or compatible object
                providing ``similarity_search``).

        Raises:
            ValueError: If ``vector_store`` is ``None`` or lacks ``similarity_search``.
        """
        if vector_store is None or not callable(getattr(vector_store, "similarity_search", None)):
            raise ValueError("vector_store must provide a callable similarity_search method.")
        self.vector_store = vector_store

    def retrieve(self, query: str, k: int = 3) -> list[Document]:
        """Retrieve the top-k relevant document chunks for a natural-language query.

        Args:
            query: Non-empty search query string.
            k: Maximum number of document chunks to return. Must be a positive integer.

        Returns:
            List of matching LangChain ``Document`` objects with preserved metadata.
            Returns ``[]`` if the underlying collection is empty.

        Raises:
            ValueError: If ``query`` is empty/non-string or ``k`` is not a positive integer.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise ValueError(f"k must be a positive integer, got {k!r}.")

        return self.vector_store.similarity_search(query, k=k)
