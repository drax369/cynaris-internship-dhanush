"""W6D5 Integration Tests for Integrated Document Chatbot, follow-ups, refusals, and Streamlit AppTest."""

from __future__ import annotations

from pathlib import Path

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
import pytest
from streamlit.testing.v1 import AppTest

from W6D4.tests.test_w6d4 import DeterministicTestEmbeddings
from W6D5.src.chatbot import DocumentChatbotService, prepare_default_w6d5_pdfs


def test_document_chatbot_pdf_followup_refusal_and_empty_states(tmp_path: Path) -> None:
    """Verify PDF ingestion, duplicate guard, memory follow-up, refusal, and Streamlit UI rendering."""

    def fake_rag_llm(prompt_value):
        text = prompt_value.to_string().lower()
        if "insufficient information" in text and "tokyo" in text:
            return AIMessage(content="Insufficient information in the supplied documents.")
        if "chunk_size" in text:
            return AIMessage(content="It uses chunk_size=400 and chunk_overlap=60 [Source: cynaris_w6_langchain_guide.pdf, p.2, chunk:c].")
        return AIMessage(content="Week 6 uses nomic-embed-text with cosine [Source: cynaris_w6_langchain_guide.pdf, p.2, chunk:c].")

    bot = DocumentChatbotService(
        persist_dir=tmp_path / "chroma_chatbot",
        collection_name="test_w6d5",
        llm=RunnableLambda(fake_rag_llm),
        embedding_function=DeterministicTestEmbeddings(),
    )
    try:
        # Empty collection handles queries gracefully with refusal
        empty_res = bot.ask_document("What model is used?")
        assert empty_res["grounded_refusal"] is True
        assert "ingest at least one PDF" in empty_res["answer"]

        pdfs = prepare_default_w6d5_pdfs(tmp_path / "raw")
        ing = bot.ingest_pdfs(pdfs)
        assert ing["total_added"] >= 3
        assert bot.ingest_pdfs(pdfs)["total_skipped"] == ing["total_added"]

        a1 = bot.ask_document("Summarize the Week 6 guide embedding config.", session_id="s_ui", min_similarity=0.0)
        assert a1["session_turns"] == 1
        assert len(a1["citations"]) >= 1

        a2 = bot.ask_document("What chunk_size does it specify?", session_id="s_ui", min_similarity=0.0)
        assert a2["session_turns"] == 2
        assert "400" in a2["answer"]

        # Unrelated query with high similarity threshold triggers grounded refusal cleanly
        a3 = bot.ask_document("Tokyo electricity bill?", session_id="s_ui", min_similarity=0.99)
        assert a3["grounded_refusal"] is True

        with pytest.raises(ValueError):
            bot.ask_document("   ")
    finally:
        bot.close()


def test_streamlit_chatbot_ui_loads_cleanly() -> None:
    """Verify Streamlit Document Chatbot UI renders without unhandled exceptions."""
    app_file = Path(__file__).resolve().parents[1] / "src" / "app.py"
    at = AppTest.from_file(str(app_file), default_timeout=15).run()
    assert not at.exception
