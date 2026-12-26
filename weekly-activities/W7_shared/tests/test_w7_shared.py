"""Unit tests for shared Week 7 Ollama client, corpus builders, metrics, and Chroma helpers."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from pypdf import PdfReader
import pytest

from W7_shared.chroma_helpers import close_chroma_client, get_or_create_cosine_collection, open_persistent_client, sha256_text
from W7_shared.corpus import BENCHMARK_QUESTIONS, ensure_shared_pdf_corpus, ensure_shared_text_corpus
from W7_shared.metrics import evaluate_query_ranking, precision_at_k, recall_at_k, summarize_metrics
from W7_shared.ollama_client import (
    GenerationParams,
    OllamaAPIClient,
    OllamaConnectionError,
    OllamaModelNotFoundError,
    OllamaTimeoutError,
    normalize_model_name,
)


def test_shared_pdf_and_text_corpus_generation(tmp_path: Path) -> None:
    pdfs = ensure_shared_pdf_corpus(tmp_path / "pdfs")
    assert len(pdfs) == 5
    for pdf in pdfs:
        reader = PdfReader(str(pdf))
        assert len(reader.pages) == 2
        extracted = "\n".join(page.extract_text() or "" for page in reader.pages)
        assert len(extracted.strip()) > 100

    txts = ensure_shared_text_corpus(tmp_path / "text_docs")
    assert len(txts) == 5
    assert len(BENCHMARK_QUESTIONS) == 10


def test_retrieval_metrics_calculation() -> None:
    retrieved = [
        "02_hybrid_retrieval_bm25_dense.pdf",
        "01_rag_chunking_and_indexing.pdf",
        "02_hybrid_retrieval_bm25_dense.pdf",
        "03_local_llm_quantization_vram.pdf",
    ]
    relevant = {"01_rag_chunking_and_indexing.pdf"}
    assert precision_at_k(retrieved, relevant, 1) == 0.0
    assert precision_at_k(retrieved, relevant, 3) == pytest.approx(1.0 / 3.0)
    assert recall_at_k(retrieved, relevant, 3) == 1.0

    row = evaluate_query_ranking("Q01", retrieved, list(relevant), latency_ms=12.4)
    assert row.reciprocal_rank == 0.5
    summary = summarize_metrics([row])
    assert summary["mrr"] == 0.5


def test_ollama_client_mocked_responses_and_errors() -> None:
    mock_session = MagicMock()
    tags_resp = MagicMock(status_code=200)
    tags_resp.json.return_value = {"models": [{"name": "llama3.2:3b"}, {"name": "nomic-embed-text:latest"}]}
    gen_resp = MagicMock(status_code=200)
    gen_resp.json.return_value = {
        "response": "Grounded summary",
        "prompt_eval_count": 20,
        "eval_count": 8,
        "load_duration": 15_000_000,
    }
    mock_session.request.side_effect = [tags_resp, tags_resp, gen_resp]

    client = OllamaAPIClient(session=mock_session)
    assert normalize_model_name("nomic-embed-text") == "nomic-embed-text:latest"
    status = client.verify_models(["llama3.2:3b", "nomic-embed-text", "missing:1b"])
    assert status == {"llama3.2:3b": True, "nomic-embed-text": True, "missing:1b": False}

    res = client.generate("Explain chunking.", params=GenerationParams(model="llama3.2:3b"))
    assert res.response == "Grounded summary"
    assert res.eval_count == 8
    assert res.load_duration_ms == 15.0

    import requests

    mock_session.request.side_effect = requests.Timeout("timed out")
    with pytest.raises(OllamaTimeoutError):
        client.generate("Explain chunking.")

    mock_session.request.side_effect = requests.ConnectionError("refused")
    with pytest.raises(OllamaConnectionError):
        client.list_models()

    not_found = MagicMock(status_code=404, text="model not found")
    mock_session.request.side_effect = [not_found]
    with pytest.raises(OllamaModelNotFoundError):
        client.generate("Explain chunking.")


def test_chroma_helpers_persistence_and_hash(tmp_path: Path) -> None:
    store_dir = tmp_path / "chroma"
    client = open_persistent_client(store_dir)
    col = get_or_create_cosine_collection(client, "w7_test")
    col.add(ids=["id1"], embeddings=[[0.1, 0.2, 0.3, 0.4]], documents=["hello"])
    assert col.count() == 1
    assert sha256_text("hello") == sha256_text("hello")
    close_chroma_client(client)
