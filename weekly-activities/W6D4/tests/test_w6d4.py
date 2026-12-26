"""W6D4 Unit Tests for ChromaDB cosine collection, 20-doc ingestion, filtering, PDF chunking, and RAG."""

from __future__ import annotations

from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

from W6D4.src.rag_store import (
    TWENTY_SAMPLE_DOCS,
    LangChainChromaRAG,
    create_w6_sample_pdf,
    parse_and_chunk_pdf,
)


class DeterministicTestEmbeddings(Embeddings):
    """Lightweight offline test embeddings for reproducible isolated unit testing."""

    def __init__(self, dim: int = 128) -> None:
        self.vec = HashingVectorizer(n_features=dim, ngram_range=(1, 2), alternate_sign=False, norm="l2")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.vec.transform(texts).toarray().astype(np.float32).tolist()

    def embed_query(self, text: str) -> List[float]:
        return self.vec.transform([text]).toarray().astype(np.float32)[0].tolist()


def test_20_docs_cosine_filter_and_pdf_rag_grounded(tmp_path: Path) -> None:
    """Verify 20-doc ChromaDB setup, cosine space, metadata filter, PDF chunking, and LCEL RAG."""
    emb = DeterministicTestEmbeddings()
    chroma_dir = tmp_path / "chroma_w6d4"
    rag = LangChainChromaRAG(persist_dir=chroma_dir, collection_name="test_w6d4", embedding_function=emb)
    try:
        docs_20 = [
            Document(
                page_content=d["text"],
                metadata={
                    "doc_id": d["doc_id"],
                    "source": d["source"],
                    "category": d["category"],
                    "page_number": d["page_number"],
                    "chunk_id": f"{d['doc_id']}_c1",
                },
            )
            for d in TWENTY_SAMPLE_DOCS
        ]
        res20 = rag.add_documents_dedup(docs_20)
        assert res20 == {"added": 20, "skipped": 0}
        assert rag.add_documents_dedup(docs_20[:4]) == {"added": 0, "skipped": 4}

        pdf_file = create_w6_sample_pdf(tmp_path / "guide.pdf")
        chunks = parse_and_chunk_pdf(pdf_file, category="w6_pdf_guide", chunk_size=400, chunk_overlap=60)
        assert len(chunks) >= 3
        rag.add_documents_dedup(chunks)

        info = rag.inspect()
        assert info["distance_space"] == "cosine"
        assert info["embedding_dimension"] == 128
        assert info["count"] == 20 + len(chunks)

        # Metadata filter enforces category
        mem_hits = rag.similarity_search("session history", top_k=3, where={"category": "memory"})
        assert len(mem_hits) > 0
        assert all(h["metadata"]["category"] == "memory" for h in mem_hits)

        fake_llm = RunnableLambda(
            lambda _: AIMessage(content="Chunk size is 400 and overlap is 60 [Source: guide.pdf, p.2, chunk:c].")
        )
        ans = rag.answer_question(
            "What chunk_size and overlap?",
            llm=fake_llm,
            top_k=3,
            where={"category": "w6_pdf_guide"},
            min_similarity=0.0,
        )
        assert len(ans["citations"]) == 3
        assert "400" in ans["answer"]
        assert ans["grounded_refusal"] is False
    finally:
        rag.close()
