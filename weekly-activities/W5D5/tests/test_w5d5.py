"""W5D5 End-to-End & Resilience Tests for LocalDocumentQABot."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from W5D1.src.ollama_client import OllamaConnectionError, OllamaResponse
from W5D3.src.pdf_ingestion import create_sample_handbook_pdf
from W5D3.tests.test_w5d3 import MockDeterministicEmbeddings
from W5D5.src.rag_pipeline import LocalDocumentQABot, create_cost_guide_pdf


def test_multi_pdf_ingestion_persistence_and_grounded_qa(tmp_path: Path) -> None:
    """Verify multi-PDF ingestion, duplicate prevention, grounded citations, and threshold refusal."""
    pdf1 = create_sample_handbook_pdf(tmp_path / "handbook.pdf")
    pdf2 = create_cost_guide_pdf(tmp_path / "cost_guide.pdf")

    mock_ollama = MagicMock()
    mock_ollama.generate.return_value = OllamaResponse(
        model="llama3.2:3b",
        content="Chunk size is 450 with overlap 75 [Source: handbook.pdf, p.2, chunk:c].",
        latency_ms=110.0,
        prompt_tokens=150,
        completion_tokens=20,
        total_tokens=170,
        tokens_per_second=181.8,
        done_reason="stop",
    )

    chroma_dir = tmp_path / "chroma"
    bot = LocalDocumentQABot(
        persist_dir=chroma_dir,
        collection_name="test_qa",
        embedding_function=MockDeterministicEmbeddings(),
        ollama_client=mock_ollama,
    )
    try:
        ingest1 = bot.ingest_pdfs([pdf1, pdf2], category="docs")
        assert ingest1["total_added"] >= 6
        assert ingest1["errors"] == []

        # Duplicate upload skips all existing chunks
        ingest_dup = bot.ingest_pdfs([pdf1], category="docs")
        assert ingest_dup["total_added"] == 0
        assert ingest_dup["total_skipped"] >= 3

        # Present answer triggers retrieval + LLM citation
        ans = bot.ask("What chunk_size does the handbook specify?", min_similarity=0.05)
        assert not ans.grounded_refusal
        assert "450" in ans.answer
        assert len(ans.citations) > 0
        assert ans.citations[0]["source"] in {"handbook.pdf", "cost_guide.pdf"}

        # Strict threshold blocks absent queries cleanly before invoking LLM
        mock_ollama.generate.reset_mock()
        refused = bot.ask("Completely unrelated underwater basket weaving?", min_similarity=0.99)
        assert refused.grounded_refusal is True
        assert mock_ollama.generate.call_count == 0
    finally:
        bot.close()

    # Reopen from persisted ChromaDB and confirm chunk count survives restart
    bot2 = LocalDocumentQABot(
        persist_dir=chroma_dir,
        collection_name="test_qa",
        embedding_function=MockDeterministicEmbeddings(),
        ollama_client=mock_ollama,
    )
    try:
        assert bot2.collection_status()["count"] == ingest1["total_added"]
    finally:
        bot2.close()


def test_corrupted_pdf_and_ollama_unavailable_handling(tmp_path: Path) -> None:
    """Verify corrupted PDF errors and offline Ollama errors return graceful structured failures."""
    bad_pdf = tmp_path / "broken.pdf"
    bad_pdf.write_bytes(b"corrupt")
    valid_pdf = create_sample_handbook_pdf(tmp_path / "handbook.pdf")

    failing_ollama = MagicMock()
    failing_ollama.generate.side_effect = OllamaConnectionError("Ollama down")

    bot = LocalDocumentQABot(
        persist_dir=tmp_path / "chroma_err",
        collection_name="err_col",
        embedding_function=MockDeterministicEmbeddings(),
        ollama_client=failing_ollama,
    )
    try:
        res = bot.ingest_pdfs([bad_pdf, valid_pdf])
        assert len(res["errors"]) == 1
        assert res["total_added"] >= 3

        ans = bot.ask("What VRAM limit applies?", min_similarity=0.05)
        assert ans.error is not None
        assert "Ollama down" in ans.error
        assert ans.grounded_refusal is True

        with pytest.raises(ValueError):
            bot.ask("   ")
    finally:
        bot.close()
