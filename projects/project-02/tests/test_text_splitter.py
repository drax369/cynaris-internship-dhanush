"""Unit tests for src.ingestion.text_splitter."""

from __future__ import annotations

import copy

import pytest
from langchain_core.documents import Document

from src.ingestion.text_splitter import split_documents


def test_long_document_is_split_into_multiple_chunks_within_limit() -> None:
    """A long document splits into multiple chunks that each respect chunk_size."""
    long_text = " ".join(f"sentence{i:03d}" for i in range(120))
    doc = Document(page_content=long_text, metadata={"source": "long.txt"})

    chunks = split_documents([doc], chunk_size=120, chunk_overlap=30)

    assert len(chunks) > 1
    assert all(isinstance(chunk, Document) for chunk in chunks)
    assert all(chunk.page_content.strip() for chunk in chunks)
    assert all(len(chunk.page_content) <= 120 for chunk in chunks)


def test_consecutive_chunks_have_overlap() -> None:
    """Consecutive chunks share overlapping text when chunk_overlap > 0."""
    words = [f"word{i:03d}" for i in range(60)]
    doc = Document(page_content=" ".join(words), metadata={"source": "overlap.txt"})

    chunks = split_documents([doc], chunk_size=100, chunk_overlap=25)

    assert len(chunks) >= 2
    for prev, curr in zip(chunks, chunks[1:]):
        tail_tokens = prev.page_content.split()[-2:]
        assert any(token in curr.page_content for token in tail_tokens)


def test_source_and_pdf_page_metadata_are_preserved() -> None:
    """Original source, file_type, and PDF page metadata are preserved on every chunk."""
    long_page = " ".join(f"alpha{i:02d}" for i in range(50))
    pdf_doc = Document(
        page_content=long_page,
        metadata={"source": "report.pdf", "file_type": "pdf", "page": 3},
    )

    chunks = split_documents([pdf_doc], chunk_size=80, chunk_overlap=15)

    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.metadata["source"] == "report.pdf"
        assert chunk.metadata["file_type"] == "pdf"
        assert chunk.metadata["page"] == 3


def test_chunk_indices_are_sequential_per_source_document() -> None:
    """chunk_index starts at 0 and increments sequentially within each source document."""
    doc_a = Document(
        page_content=" ".join(f"docA_{i}" for i in range(45)),
        metadata={"source": "a.txt"},
    )
    doc_b_page0 = Document(
        page_content=" ".join(f"docB0_{i}" for i in range(30)),
        metadata={"source": "b.pdf", "file_type": "pdf", "page": 0},
    )
    doc_b_page1 = Document(
        page_content=" ".join(f"docB1_{i}" for i in range(30)),
        metadata={"source": "b.pdf", "file_type": "pdf", "page": 1},
    )

    chunks = split_documents([doc_a, doc_b_page0, doc_b_page1], chunk_size=70, chunk_overlap=10)

    a_indices = [c.metadata["chunk_index"] for c in chunks if c.metadata["source"] == "a.txt"]
    b_indices = [c.metadata["chunk_index"] for c in chunks if c.metadata["source"] == "b.pdf"]

    assert len(a_indices) > 1
    assert len(b_indices) > 2
    assert a_indices == list(range(len(a_indices)))
    assert b_indices == list(range(len(b_indices)))


@pytest.mark.parametrize("bad_size", [0, -1, -100, False])
def test_invalid_chunk_size_raises_value_error(bad_size: int) -> None:
    """Non-positive or invalid chunk_size raises ValueError."""
    doc = Document(page_content="Sample text", metadata={"source": "sample.txt"})
    with pytest.raises(ValueError, match="chunk_size"):
        split_documents([doc], chunk_size=bad_size, chunk_overlap=0)


@pytest.mark.parametrize("bad_overlap", [-1, -20, 100, 150, True])
def test_invalid_chunk_overlap_raises_value_error(bad_overlap: int) -> None:
    """Negative or >= chunk_size chunk_overlap raises ValueError."""
    doc = Document(page_content="Sample text", metadata={"source": "sample.txt"})
    with pytest.raises(ValueError, match="chunk_overlap"):
        split_documents([doc], chunk_size=100, chunk_overlap=bad_overlap)


def test_empty_input_and_whitespace_documents_return_empty_list() -> None:
    """Empty input list or whitespace-only documents return an empty list."""
    assert split_documents([]) == []

    whitespace_docs = [
        Document(page_content="", metadata={"source": "empty.txt"}),
        Document(page_content="   \n\t  ", metadata={"source": "blank.txt"}),
    ]
    assert split_documents(whitespace_docs, chunk_size=100, chunk_overlap=20) == []


def test_original_documents_are_not_mutated() -> None:
    """Splitting does not mutate the original Document objects or their metadata."""
    original = Document(
        page_content=" ".join(f"item{i}" for i in range(40)),
        metadata={"source": "immutable.txt", "nested": {"tag": "v1"}},
    )
    snapshot = copy.deepcopy(original)

    chunks = split_documents([original], chunk_size=60, chunk_overlap=10)

    assert len(chunks) > 1
    assert original == snapshot
    assert "chunk_index" not in original.metadata
    chunks[0].metadata["nested"]["tag"] = "mutated"
    assert original.metadata["nested"]["tag"] == "v1"
