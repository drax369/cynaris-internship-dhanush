"""W5D4 Unit Tests for SemanticSearchService, similarity thresholding, filtering, and P@K/R@K/MRR."""

from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document
import pytest

from W5D3.tests.test_w5d3 import MockDeterministicEmbeddings
from W5D3.src.vector_store import ChromaVectorStoreManager
from W5D4.src.semantic_search import (
    RetrievalEvalCase,
    SemanticSearchService,
    compute_precision_recall_mrr,
    evaluate_retrieval_suite,
)


def test_compute_precision_recall_mrr_metrics() -> None:
    """Verify exact Precision@K, Recall@K, MRR, and out-of-domain negative case scoring."""
    m1 = compute_precision_recall_mrr(["d2", "d1", "d9"], ["d1"], k=3)
    assert m1["precision_at_k"] == round(1 / 3, 4)
    assert m1["recall_at_k"] == 1.0
    assert m1["reciprocal_rank"] == 0.5

    m_empty = compute_precision_recall_mrr([], [], k=3)
    assert m_empty == {"precision_at_k": 1.0, "recall_at_k": 1.0, "reciprocal_rank": 1.0}


def test_semantic_search_threshold_and_metadata_filtering(tmp_path: Path) -> None:
    """Verify threshold rejects irrelevant hits and category metadata filter narrows retrieval."""
    mgr = ChromaVectorStoreManager(
        persist_dir=tmp_path / "chroma_w5d4",
        collection_name="eval_col",
        embedding_function=MockDeterministicEmbeddings(),
    )
    try:
        docs = [
            Document(
                page_content="Semantic caching checks cosine similarity threshold 0.92 with Redis TTL.",
                metadata={"doc_id": "d_cache", "source": "cost.md", "category": "cost_optimization", "page_number": 1, "chunk_id": "c_cache"},
            ),
            Document(
                page_content="PDF extraction uses pypdf PdfReader and preserves page_number provenance.",
                metadata={"doc_id": "d_pdf", "source": "pdf.md", "category": "rag_engineering", "page_number": 2, "chunk_id": "c_pdf"},
            ),
        ]
        mgr.add_documents(docs)
        svc = SemanticSearchService(mgr, default_threshold=0.05)

        res_filtered = svc.search("Redis cache TTL threshold", top_k=2, min_similarity=0.05, where={"category": "cost_optimization"})
        assert res_filtered["returned_count"] == 1
        assert res_filtered["results"][0]["metadata"]["doc_id"] == "d_cache"

        # Very strict threshold drops unrelated queries cleanly
        res_strict = svc.search("chocolate cake recipe baking", top_k=2, min_similarity=0.95)
        assert res_strict["returned_count"] == 0

        eval_res = evaluate_retrieval_suite(
            svc,
            [RetrievalEvalCase("q1", "Redis cache cosine", ["d_cache"], category_filter="cost_optimization")],
            k=2,
            min_similarity=0.05,
        )
        assert eval_res["filtered_macro"]["recall_at_k"] == 1.0

        with pytest.raises(ValueError):
            svc.search("query", min_similarity=1.5)
    finally:
        mgr.close()
