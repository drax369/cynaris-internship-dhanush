"""W5D3 Tests for persistent ChromaDB CRUD, duplicate handling, metadata filtering, and PDF ingestion."""

from __future__ import annotations

from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
import numpy as np
import pytest
from sklearn.feature_extraction.text import HashingVectorizer

from W5D3.src.pdf_ingestion import PDFIngestionError, create_sample_handbook_pdf, extract_and_chunk_pdf
from W5D3.src.vector_store import ChromaVectorStoreManager


class MockDeterministicEmbeddings(Embeddings):
    """Fast local test embeddings so unit tests run isolated without requiring a live Ollama process."""

    def __init__(self, dim: int = 128) -> None:
        self.dim = dim
        self.vec = HashingVectorizer(n_features=dim, ngram_range=(1, 2), alternate_sign=False, norm="l2")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        arr = self.vec.transform(texts).toarray().astype(np.float32)
        return arr.tolist()

    def embed_query(self, text: str) -> List[float]:
        arr = self.vec.transform([text]).toarray().astype(np.float32)[0]
        return arr.tolist()


def test_chromadb_persistence_crud_and_duplicate_guard(tmp_path: Path) -> None:
    """Verify cosine collection creation, persistence across reopen, duplicate skipping, update, and delete."""
    persist_dir = tmp_path / "chroma_db"
    emb = MockDeterministicEmbeddings()

    mgr = ChromaVectorStoreManager(persist_dir=persist_dir, collection_name="test_w5d3", embedding_function=emb)
    try:
        docs = [
            Document(
                page_content="ChromaDB stores HNSW embeddings with cosine distance.",
                metadata={"doc_id": "d1", "source": "notes.md", "category": "vector_db", "page_number": 1, "chunk_id": "c1"},
            ),
            Document(
                page_content="Ollama serves Llama 3.2 3B quantized Q4_K_M weights locally.",
                metadata={"doc_id": "d2", "source": "notes.md", "category": "llm", "page_number": 2, "chunk_id": "c2"},
            ),
        ]
        res1 = mgr.add_documents(docs, skip_duplicates=True)
        assert res1["added"] == 2 and res1["skipped_duplicates"] == 0

        # Re-adding identical docs must skip cleanly
        res2 = mgr.add_documents(docs, skip_duplicates=True)
        assert res2["added"] == 0 and res2["skipped_duplicates"] == 2

        info = mgr.inspect_collection()
        assert info["count"] == 2
        assert info["distance_space"] == "cosine"
        assert info["embedding_dimension"] == 128

        # Metadata filter restricts hits cleanly to category='llm'
        hits = mgr.similarity_search("embeddings vector distance", top_k=3, where={"category": "llm"})
        assert len(hits) == 1
        assert hits[0]["metadata"]["chunk_id"] == "c2"

        # Update + Delete
        mgr.upsert_document("c1", "Updated ChromaDB vector storage note.", {"doc_id": "d1", "source": "notes.md", "category": "vector_db", "page_number": 1})
        assert mgr.delete_documents(["c2"]) == 1
        assert mgr.count() == 1
    finally:
        mgr.close()

    # Reopen from disk to prove persistence
    mgr_reopened = ChromaVectorStoreManager(persist_dir=persist_dir, collection_name="test_w5d3", embedding_function=emb)
    try:
        assert mgr_reopened.count() == 1
        hits_after = mgr_reopened.similarity_search("Updated ChromaDB", top_k=1)
        assert hits_after[0]["text"].startswith("Updated ChromaDB")
    finally:
        mgr_reopened.close()


def test_pdf_creation_extraction_chunking_and_invalid_pdf(tmp_path: Path) -> None:
    """Verify PDF fixture extraction preserves exact page numbers and rejects malformed/empty PDFs."""
    pdf_path = create_sample_handbook_pdf(tmp_path / "handbook.pdf")
    chunks = extract_and_chunk_pdf(pdf_path, doc_id="handbook", category="guide", chunk_size=400, chunk_overlap=50)
    assert len(chunks) >= 4
    pages_seen = {c.metadata["page_number"] for c in chunks}
    assert pages_seen == {1, 2, 3, 4}

    bad_pdf = tmp_path / "corrupted.pdf"
    bad_pdf.write_bytes(b"NOT_A_REAL_PDF_FILE")
    with pytest.raises(PDFIngestionError):
        extract_and_chunk_pdf(bad_pdf)

    empty_pdf = tmp_path / "empty.pdf"
    empty_pdf.write_bytes(b"")
    with pytest.raises(PDFIngestionError):
        extract_and_chunk_pdf(empty_pdf)
