"""Text chunking utilities using LangChain's RecursiveCharacterTextSplitter."""

from __future__ import annotations

from collections import defaultdict
import copy

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def _validate_chunk_params(chunk_size: int, chunk_overlap: int) -> None:
    """Validate chunk_size and chunk_overlap parameters."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}.")
    if isinstance(chunk_overlap, bool) or not isinstance(chunk_overlap, int) or chunk_overlap < 0:
        raise ValueError(f"chunk_overlap must be a non-negative integer, got {chunk_overlap!r}.")
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be smaller than chunk_size ({chunk_size})."
        )


def split_documents(
    documents: list[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[Document]:
    """Split LangChain Documents into overlapping chunks while preserving metadata.

    Each returned chunk preserves the original document metadata (such as ``source``
    and ``page``) and adds a sequential ``chunk_index`` starting at ``0`` within each
    source document. Original ``Document`` objects are never mutated.

    Args:
        documents: Input list of LangChain ``Document`` objects to split.
        chunk_size: Maximum character length per chunk. Must be positive.
        chunk_overlap: Character overlap between consecutive chunks. Must be
            non-negative and strictly smaller than ``chunk_size``.

    Returns:
        A list of non-empty chunked LangChain ``Document`` objects.

    Raises:
        ValueError: If ``chunk_size`` or ``chunk_overlap`` fails validation.
    """
    _validate_chunk_params(chunk_size, chunk_overlap)

    if not documents:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    chunk_counts: dict[tuple[str, object], int] = defaultdict(int)
    chunked_documents: list[Document] = []

    for doc_pos, doc in enumerate(documents):
        if not doc.page_content or not doc.page_content.strip():
            continue

        source = doc.metadata.get("source") if doc.metadata else None
        source_key: tuple[str, object] = (
            ("source", source) if source is not None else ("doc_pos", doc_pos)
        )

        raw_chunks = splitter.split_documents([doc])
        for chunk in raw_chunks:
            if not chunk.page_content or not chunk.page_content.strip():
                continue

            metadata = copy.deepcopy(doc.metadata) if doc.metadata else {}
            metadata["chunk_index"] = chunk_counts[source_key]
            chunk_counts[source_key] += 1

            chunked_documents.append(
                Document(page_content=chunk.page_content, metadata=metadata)
            )

    return chunked_documents
