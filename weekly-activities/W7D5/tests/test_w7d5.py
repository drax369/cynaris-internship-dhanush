"""Offline unit, integration, MLflow, and Streamlit AppTest suite for W7D5 Capstone."""

from __future__ import annotations

import hashlib
from pathlib import Path

from streamlit.testing.v1 import AppTest

from W7D5.src.capstone_engine import ABSTENTION_TEXT, CapstoneRAGService, DocumentInput
from W7D5.src.mlops_eval import compute_groundedness_diagnostics, log_capstone_run_to_mlflow


def _hash_embed(texts: list[str], dim: int = 32) -> list[list[float]]:
    out: list[list[float]] = []
    for text in texts:
        vec = [0.0] * dim
        for tok in text.lower().split():
            idx = int(hashlib.sha256(tok.encode("utf-8")).hexdigest(), 16) % dim
            vec[idx] += 1.0
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        out.append([v / norm for v in vec])
    return out


def _fake_chat(messages: list[dict[str, str]], model: str) -> str:
    last_user = messages[-1]["content"].lower()
    question_part = last_user.split("question:")[-1]
    if "tokyo" in question_part:
        return ABSTENTION_TEXT
    if "metadata" in question_part:
        return "It requires doc_id, source, page_number, and topic [Source: 01_rag_chunking_and_indexing.pdf, p.2, chunk:c]."
    return "Week 7 uses chunk_size=450 and chunk_overlap=75 [Source: 01_rag_chunking_and_indexing.pdf, p.1, chunk:c]."


def test_w7d5_capstone_ingestion_langgraph_memory_and_mlflow(tmp_path: Path) -> None:
    service = CapstoneRAGService(
        persist_dir=tmp_path / "chroma_store",
        collection_name="test_w7d5_cap",
        min_dense_similarity=0.05,
        embed_fn=_hash_embed,
        chat_fn=_fake_chat,
    )
    try:
        # Ingest shared PDFs + extra TXT doc, then resubmit to verify duplicate guard
        first = service.ingest_shared_w7_pdfs(tmp_path / "pdfs")
        assert first["files_submitted"] == 5
        assert first["added_chunks"] >= 10
        assert first["skipped_duplicates"] == 0

        extra = service.ingest_files([DocumentInput(filename="notes.txt", data=b"Additional note on Week 7 RAG pipelines.")])
        assert extra["added_chunks"] == 1

        dup = service.ingest_shared_w7_pdfs(tmp_path / "pdfs")
        assert dup["added_chunks"] == 0
        assert dup["skipped_duplicates"] == first["added_chunks"]

        # Test all three retrieval modes
        assert len(service.retrieve("chunk_size 450", mode="hybrid", top_k=3)) >= 1
        assert len(service.retrieve("chunk_size 450", mode="dense", top_k=3)) >= 1
        assert len(service.retrieve("chunk_size 450", mode="bm25", top_k=3)) >= 1

        # Turn 1 + Turn 2 follow-up query expansion + Turn 3 abstention
        t1 = service.ask("What chunk_size does Guide 01 recommend?", retrieval_mode="hybrid")
        assert not t1["abstained"]
        assert "450" in t1["answer"]

        t2 = service.ask("Which metadata keys does that guide specify?", retrieval_mode="hybrid")
        assert "What chunk_size" in t2["effective_query"]
        assert "page_number" in t2["answer"]

        t3 = service.ask("What was the Q3 server electricity bill in Tokyo?", retrieval_mode="hybrid")
        assert t3["abstained"] is True
        assert t3["answer"] == ABSTENTION_TEXT

        diag = compute_groundedness_diagnostics([t1, t2, t3])
        assert diag["total_queries"] == 3.0
        assert diag["abstained_count"] == 1.0

        run_id = log_capstone_run_to_mlflow(
            run_name="test_w7d5_run",
            params={"retrieval_mode": "hybrid", "top_k": 3},
            metrics=diag,
            tracking_dir=tmp_path / "mlruns",
        )
        assert isinstance(run_id, str) and len(run_id) > 8
    finally:
        service.close()


def test_w7d5_streamlit_apptest_ui_flow(tmp_path: Path) -> None:
    app_file = Path(__file__).resolve().parents[1] / "src" / "app.py"
    service = CapstoneRAGService(
        persist_dir=tmp_path / "ui_chroma",
        collection_name="test_w7d5_ui",
        min_dense_similarity=0.05,
        embed_fn=_hash_embed,
        chat_fn=_fake_chat,
    )
    try:
        at = AppTest.from_file(str(app_file), default_timeout=15)
        at.session_state["w7d5_service"] = service
        at.run()
        assert not at.exception
        assert len(at.info) >= 1

        service.ingest_files([DocumentInput(filename="guide.txt", data=b"Week 7 RAG guide specifies chunk_size 450 and metadata keys.")])
        at.run()
        assert not at.exception

        at.chat_input[0].set_value("What chunk_size is specified?").run()
        assert not at.exception
        assert len(at.session_state["w7d5_turns"]) == 1
        assert "450" in at.session_state["w7d5_turns"][0]["answer"]
    finally:
        service.close()
