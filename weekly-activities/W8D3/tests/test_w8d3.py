"""Comprehensive tests for W8D3 Haystack BM25 vs Dense retrieval, API, and evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from W8D3.src.api import create_app
from W8D3.src.config import W8D3Settings
from W8D3.src.corpus import BENCHMARK_10_QUESTIONS, ensure_w8d3_pdf_corpus
from W8D3.src.evaluation import (
    generate_comparison_chart,
    run_benchmark_comparison,
    score_single_query,
    write_w8d3_report,
)
from W8D3.src.haystack_rag import HaystackRetrievalService


def test_pdf_ingestion_indexing_and_retrieval_comparison(
    tmp_path: Path,
    mock_embedders: tuple[object, object],
    mock_generator: object,
) -> None:
    """Verify 5-PDF ingestion, BM25/Dense indexing parity, and 10-question benchmark evaluation."""
    pdf_dir = tmp_path / "pdfs"
    proc_dir = tmp_path / "processed"
    pdfs = ensure_w8d3_pdf_corpus(pdf_dir=pdf_dir, processed_dir=proc_dir)
    assert len(pdfs) == 5
    assert (proc_dir / "w8d3_10_questions.json").exists()

    doc_emb, txt_emb = mock_embedders
    service = HaystackRetrievalService(
        settings=W8D3Settings(top_k=3),
        doc_embedder=doc_emb,
        text_embedder=txt_emb,
        chat_generator=mock_generator,
    )
    status = service.index_pdfs(pdfs)
    assert status["indexed_pdf_count"] == 5
    assert status["chunk_count"] >= 5
    assert status["bm25_store_count"] == status["chunk_count"]
    assert status["dense_store_count"] == status["chunk_count"]

    bm25_out = service.query("ERR-CACHE-304 Redis allkeys-lru", method="bm25", top_k=3)
    dense_out = service.query("ERR-CACHE-304 Redis allkeys-lru", method="dense", top_k=3)
    assert bm25_out["retrieved_passages"][0]["source"] == "01_redis_semantic_caching.pdf"
    assert dense_out["retrieved_passages"][0]["source"] == "01_redis_semantic_caching.pdf"

    comparison = run_benchmark_comparison(service, questions=BENCHMARK_10_QUESTIONS)
    assert comparison["bm25"]["questions_evaluated"] == 10
    assert comparison["dense"]["questions_evaluated"] == 10
    assert 0.0 <= comparison["bm25"]["mrr"] <= 1.0
    assert 0.0 <= comparison["dense"]["mrr"] <= 1.0

    chart = generate_comparison_chart(comparison, tmp_path / "chart.png")
    report = write_w8d3_report(comparison, tmp_path / "report.md")
    assert chart.exists() and chart.stat().st_size > 1000
    assert report.exists() and "BM25 vs Dense" in report.read_text(encoding="utf-8")


def test_validation_and_error_handling(
    tmp_path: Path,
    mock_embedders: tuple[object, object],
    mock_generator: object,
) -> None:
    """Verify config guards, missing PDF errors, empty query rejection, and invalid method errors."""
    with pytest.raises(ValueError, match="split_length"):
        W8D3Settings(split_length=10, split_overlap=10)
    with pytest.raises(ValueError, match="top_k"):
        W8D3Settings(top_k=0)

    doc_emb, txt_emb = mock_embedders
    service = HaystackRetrievalService(
        settings=W8D3Settings(),
        doc_embedder=doc_emb,
        text_embedder=txt_emb,
        chat_generator=mock_generator,
    )
    with pytest.raises(RuntimeError, match="No documents indexed"):
        service.query("valid query", method="bm25")
    with pytest.raises(FileNotFoundError, match="No valid PDF"):
        service.index_pdfs([tmp_path / "missing.pdf"])

    pdfs = ensure_w8d3_pdf_corpus(tmp_path / "pdfs", tmp_path / "proc")
    service.index_pdfs(pdfs)

    with pytest.raises(ValueError, match="empty"):
        service.query("   ", method="bm25")
    with pytest.raises(ValueError, match="Unsupported retrieval method"):
        service.query("valid query", method="sql")
    with pytest.raises(ValueError, match="top_k"):
        service.query("valid query", method="dense", top_k=0)


def test_evaluation_metric_math_and_failure_detection() -> None:
    """Verify Precision@K, Recall@K, MRR, and retrieval/generation failure classification."""
    spec = {
        "query_id": "T1",
        "category": "exact_identifier",
        "question": "Q",
        "relevant_docs": ["target.pdf"],
        "expected_terms": ["alpha", "beta"],
    }
    miss_out = {
        "answer": "Insufficient evidence in retrieved context.",
        "retrieval_ms": 1.2,
        "generation_ms": 10.0,
        "retrieved_passages": [
            {"doc_id": "c1", "source": "other1.pdf", "score": 0.9},
            {"doc_id": "c2", "source": "other2.pdf", "score": 0.5},
        ],
    }
    rec_miss = score_single_query(spec, miss_out)
    assert rec_miss.precision_at_1 == 0.0
    assert rec_miss.recall_at_3 == 0.0
    assert rec_miss.reciprocal_rank == 0.0
    assert rec_miss.quality_verdict == "retrieval_miss"

    rank2_out = {
        "answer": "Uses alpha and beta constants cleanly.",
        "retrieval_ms": 1.1,
        "generation_ms": 12.0,
        "retrieved_passages": [
            {"doc_id": "c1", "source": "other1.pdf", "score": 0.8},
            {"doc_id": "c2", "source": "target.pdf", "score": 0.7},
            {"doc_id": "c3", "source": "other2.pdf", "score": 0.4},
        ],
    }
    rec_r2 = score_single_query(spec, rank2_out)
    assert rec_r2.precision_at_1 == 0.0
    assert rec_r2.precision_at_3 == 0.3333
    assert rec_r2.recall_at_3 == 1.0
    assert rec_r2.reciprocal_rank == 0.5
    assert rec_r2.answer_term_coverage == 1.0
    assert rec_r2.quality_verdict == "grounded_suboptimal_rank"


def test_fastapi_endpoints_and_input_validation(
    tmp_path: Path,
    mock_embedders: tuple[object, object],
    mock_generator: object,
) -> None:
    """Verify FastAPI /health, /documents, /query (bm25/dense/422), and /evaluation."""
    pdfs = ensure_w8d3_pdf_corpus(tmp_path / "pdfs", tmp_path / "proc")
    doc_emb, txt_emb = mock_embedders
    service = HaystackRetrievalService(
        settings=W8D3Settings(top_k=3),
        doc_embedder=doc_emb,
        text_embedder=txt_emb,
        chat_generator=mock_generator,
    )
    service.index_pdfs(pdfs)

    summary_path = tmp_path / "summary.json"
    summary_path.write_text(json.dumps({"bm25": {"mrr": 0.9}, "dense": {"mrr": 0.95}}), encoding="utf-8")

    app = create_app(service=service, auto_index_default=False, eval_summary_path=summary_path)
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "healthy"
    assert r_health.json()["indexed_pdfs"] == 5

    r_docs = client.get("/documents")
    assert r_docs.status_code == 200
    assert r_docs.json()["chunk_count"] == service.chunk_count

    r_q_bm25 = client.post("/query", json={"question": "What triggers ERR-CACHE-304?", "method": "bm25", "top_k": 3})
    assert r_q_bm25.status_code == 200
    assert r_q_bm25.json()["method"] == "bm25"

    r_q_dense = client.post("/query", json={"question": "Why does PCIe transfer stall cold boot?", "method": "dense", "top_k": 3})
    assert r_q_dense.status_code == 200
    assert r_q_dense.json()["method"] == "dense"

    r_bad_method = client.post("/query", json={"question": "hello world", "method": "hybrid", "top_k": 3})
    assert r_bad_method.status_code == 422

    r_bad_q = client.post("/query", json={"question": "a", "method": "bm25", "top_k": 3})
    assert r_bad_q.status_code == 422

    r_eval = client.get("/evaluation")
    assert r_eval.status_code == 200
    assert r_eval.json()["dense"]["mrr"] == 0.95

    r_traversal = client.post("/index", json={"pdf_dir": "C:/Windows/System32"})
    assert r_traversal.status_code == 400
    assert "W8D3/data" in r_traversal.json()["detail"]
