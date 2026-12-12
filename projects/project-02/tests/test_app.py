"""Unit and API tests for FastAPI app.py using dependency injection and temp dirs."""

from __future__ import annotations

import importlib
import math
import os
from pathlib import Path
import socket
import sys
from typing import Any

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
import pytest

from src.generation.answer_generator import AnswerGenerator
from src.rag_pipeline import RAGPipeline
from src.retrieval.retriever import Retriever
from src.retrieval.vector_store import VectorStore


class _MockEmbeddingModel:
    """Deterministic keyword-projection embedding mock (no model downloads)."""

    _KEYWORDS = ("chroma", "langchain", "rag", "groq", "pdf", "fastapi")

    def _encode(self, text: str) -> list[float]:
        lowered = text.lower()
        vec = [1.0 if kw in lowered else 0.0 for kw in self._KEYWORDS]
        vec.append(0.1)
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._encode(text)


class _FakeLLM:
    """Injectable fake LLM returning deterministic responses."""

    def __init__(self, reply: str = "Grounded API answer [source=guide.txt].") -> None:
        self.reply = reply
        self.calls: list[Any] = []

    def invoke(self, prompt_value: Any) -> AIMessage:
        self.calls.append(prompt_value)
        return AIMessage(content=self.reply)


def _build_test_pipeline(
    tmp_path: Path,
    collection_name: str = "api_test_collection",
    llm: Any | None = None,
) -> RAGPipeline:
    store = VectorStore(
        embedding_model=_MockEmbeddingModel(),  # type: ignore[arg-type]
        collection_name=collection_name,
        persist_directory=tmp_path / "chroma_db",
    )
    return RAGPipeline(
        retriever=Retriever(store),
        answer_generator=AnswerGenerator(llm=llm or _FakeLLM()),
    )


def _setup_data_dir(tmp_path: Path) -> tuple[Path, Path]:
    project_root = tmp_path / "project"
    data_raw = project_root / "data" / "raw"
    data_raw.mkdir(parents=True)
    return project_root, project_root / "data"


def test_import_app_has_no_model_or_network_side_effects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Importing app.py does not initialize EmbeddingModel, Groq, or network calls."""
    monkeypatch.setattr(
        socket,
        "create_connection",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Network call on import")),
    )
    import src.rag_pipeline as rag_mod

    monkeypatch.setattr(
        rag_mod,
        "create_rag_pipeline",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Pipeline created on import")),
    )

    sys.modules.pop("app", None)
    imported_app = importlib.import_module("app")
    assert hasattr(imported_app, "app")
    assert hasattr(imported_app, "create_app")


def test_lifespan_initializes_pipeline_exactly_once(tmp_path: Path) -> None:
    """create_app invokes pipeline_factory exactly once during lifespan startup."""
    from app import create_app

    project_root, data_dir = _setup_data_dir(tmp_path)
    calls = 0

    def _factory() -> RAGPipeline:
        nonlocal calls
        calls += 1
        return _build_test_pipeline(tmp_path, collection_name="lifespan_once")

    test_app = create_app(
        pipeline_factory=_factory,
        allowed_data_dir=data_dir,
        project_root=project_root,
    )
    assert calls == 0

    with TestClient(test_app) as client:
        assert calls == 1
        r1 = client.get("/health")
        r2 = client.get("/health")
        assert r1.status_code == 200
        assert r2.status_code == 200
        assert calls == 1


def test_health_endpoint_ready_and_unavailable(tmp_path: Path) -> None:
    """GET /health returns 200 with collection metadata when ready and 503 when startup fails."""
    from app import create_app

    project_root, data_dir = _setup_data_dir(tmp_path)
    ready_pipeline = _build_test_pipeline(tmp_path, collection_name="health_col")
    ready_app = create_app(
        pipeline=ready_pipeline,
        allowed_data_dir=data_dir,
        project_root=project_root,
    )

    with TestClient(ready_app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {
            "status": "ok",
            "pipeline_ready": True,
            "collection_name": "health_col",
            "collection_count": 0,
            "detail": None,
        }

    def _failing_factory() -> RAGPipeline:
        raise ValueError("Missing GROQ_API_KEY gsk_should_never_leak")

    broken_app = create_app(
        pipeline_factory=_failing_factory,
        allowed_data_dir=data_dir,
        project_root=project_root,
    )

    with TestClient(broken_app) as client:
        resp = client.get("/health")
        assert resp.status_code == 503
        body = resp.json()
        assert body["status"] == "unavailable"
        assert body["pipeline_ready"] is False
        assert "gsk_should_never_leak" not in resp.text

        ask_resp = client.post("/ask", json={"question": "Hello?"})
        assert ask_resp.status_code == 503
        ingest_resp = client.post("/ingest", json={})
        assert ingest_resp.status_code == 503


def test_ingest_and_idempotency_with_fake_pipeline(tmp_path: Path) -> None:
    """POST /ingest indexes documents into the pipeline VectorStore and avoids duplicates."""
    from app import create_app

    project_root, data_dir = _setup_data_dir(tmp_path)
    (data_dir / "raw" / "rag_notes.txt").write_text(
        "ChromaDB and LangChain power semantic RAG retrieval.",
        encoding="utf-8",
    )

    pipeline = _build_test_pipeline(tmp_path, collection_name="ingest_col")
    test_app = create_app(
        pipeline=pipeline,
        allowed_data_dir=data_dir,
        project_root=project_root,
    )

    with TestClient(test_app) as client:
        first = client.post("/ingest", json={})
        assert first.status_code == 200
        first_body = first.json()
        assert first_body == {
            "files_processed": 1,
            "documents_loaded": 1,
            "chunks_created": 1,
            "chunks_added": 1,
            "collection_count": 1,
        }

        second = client.post(
            "/ingest",
            json={"directory_path": "data/raw", "chunk_size": 500, "chunk_overlap": 50},
        )
        assert second.status_code == 200
        second_body = second.json()
        assert second_body["chunks_created"] == 1
        assert second_body["chunks_added"] == 0
        assert second_body["collection_count"] == 1

        health = client.get("/health")
        assert health.json()["collection_count"] == 1


def test_ingest_rejects_path_traversal_external_and_symlink_escapes(tmp_path: Path) -> None:
    """POST /ingest returns 403 for .. traversal, outside absolute paths, and symlink escapes."""
    from app import create_app

    project_root, data_dir = _setup_data_dir(tmp_path)
    outside_dir = tmp_path / "outside_secret_dir"
    outside_dir.mkdir()
    (outside_dir / "secret.txt").write_text("Outside content", encoding="utf-8")

    pipeline = _build_test_pipeline(tmp_path, collection_name="security_col")
    test_app = create_app(
        pipeline=pipeline,
        allowed_data_dir=data_dir,
        project_root=project_root,
    )

    with TestClient(test_app) as client:
        traversal = client.post("/ingest", json={"directory_path": "data/../outside_secret_dir"})
        assert traversal.status_code == 403

        parent_traversal = client.post("/ingest", json={"directory_path": "../outside_secret_dir"})
        assert parent_traversal.status_code == 403

        absolute_outside = client.post("/ingest", json={"directory_path": str(outside_dir)})
        assert absolute_outside.status_code == 403

        symlink_path = data_dir / "escape_link"
        try:
            os.symlink(outside_dir, symlink_path, target_is_directory=True)
        except OSError:
            pytest.skip("Symlink creation requires elevated privileges in this environment.")

        symlink_resp = client.post("/ingest", json={"directory_path": "data/escape_link"})
        assert symlink_resp.status_code == 403


def test_ingest_missing_invalid_directory_and_chunk_validation(tmp_path: Path) -> None:
    """POST /ingest handles missing dirs (404), files (400), and invalid chunk params (422)."""
    from app import create_app

    project_root, data_dir = _setup_data_dir(tmp_path)
    sample_file = data_dir / "raw" / "not_a_dir.txt"
    sample_file.write_text("Plain text file", encoding="utf-8")

    pipeline = _build_test_pipeline(tmp_path, collection_name="validation_col")
    test_app = create_app(
        pipeline=pipeline,
        allowed_data_dir=data_dir,
        project_root=project_root,
    )

    with TestClient(test_app) as client:
        missing = client.post("/ingest", json={"directory_path": "data/missing_sub"})
        assert missing.status_code == 404

        not_dir = client.post("/ingest", json={"directory_path": "data/raw/not_a_dir.txt"})
        assert not_dir.status_code == 400

        bad_size = client.post("/ingest", json={"chunk_size": 0, "chunk_overlap": 0})
        assert bad_size.status_code == 422

        bad_overlap_neg = client.post("/ingest", json={"chunk_size": 100, "chunk_overlap": -1})
        assert bad_overlap_neg.status_code == 422

        bad_overlap_ge = client.post("/ingest", json={"chunk_size": 100, "chunk_overlap": 100})
        assert bad_overlap_ge.status_code == 422

        bool_size = client.post("/ingest", json={"chunk_size": True})
        assert bool_size.status_code == 422


def test_ask_success_custom_k_and_validation(tmp_path: Path) -> None:
    """POST /ask returns grounded answers with sources, forwards k, and rejects bad inputs."""
    from app import create_app

    project_root, data_dir = _setup_data_dir(tmp_path)
    (data_dir / "raw" / "chroma.txt").write_text(
        "ChromaDB persists embeddings for fast semantic search.",
        encoding="utf-8",
    )
    (data_dir / "raw" / "fastapi.txt").write_text(
        "FastAPI serves the RAG pipeline over HTTP.",
        encoding="utf-8",
    )

    class _SpyPipeline:
        def __init__(self, inner: RAGPipeline) -> None:
            self.inner = inner
            self.retriever = inner.retriever
            self.calls: list[tuple[str, int]] = []

        def ask(self, question: str, k: int = 3) -> dict[str, Any]:
            self.calls.append((question, k))
            return self.inner.ask(question, k=k)

    base_pipeline = _build_test_pipeline(tmp_path, collection_name="ask_col")
    spy = _SpyPipeline(base_pipeline)
    test_app = create_app(
        pipeline=spy,  # type: ignore[arg-type]
        allowed_data_dir=data_dir,
        project_root=project_root,
    )

    with TestClient(test_app) as client:
        ingest_resp = client.post("/ingest", json={})
        assert ingest_resp.status_code == 200

        ask_resp = client.post("/ask", json={"question": "  How does ChromaDB work?  ", "k": 1})
        assert ask_resp.status_code == 200
        body = ask_resp.json()
        assert body["question"] == "How does ChromaDB work?"
        assert body["answer"] == "Grounded API answer [source=guide.txt]."
        assert body["retrieved_document_count"] == 1
        assert len(body["sources"]) == 1
        assert spy.calls[-1] == ("How does ChromaDB work?", 1)

        for bad_q in ("", "   ", "\n\t"):
            resp = client.post("/ask", json={"question": bad_q})
            assert resp.status_code == 422

        for bad_k in (0, -2, 21, True, False, "two"):
            resp = client.post("/ask", json={"question": "Valid?", "k": bad_k})
            assert resp.status_code == 422


def test_ask_pipeline_error_does_not_leak_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Upstream RuntimeErrors return 502 without leaking API keys or tracebacks."""
    from app import create_app

    secret = "gsk_super_secret_test_token_12345"
    monkeypatch.setenv("GROQ_API_KEY", secret)

    class _FailingLLM:
        def invoke(self, prompt_value: Any) -> AIMessage:
            raise ConnectionError(f"Upstream auth failed with key {secret}")

    project_root, data_dir = _setup_data_dir(tmp_path)
    (data_dir / "raw" / "doc.txt").write_text("Sample indexed text.", encoding="utf-8")

    pipeline = _build_test_pipeline(
        tmp_path,
        collection_name="error_col",
        llm=_FailingLLM(),
    )
    test_app = create_app(
        pipeline=pipeline,
        allowed_data_dir=data_dir,
        project_root=project_root,
    )

    with TestClient(test_app) as client:
        assert client.post("/ingest", json={}).status_code == 200
        resp = client.post("/ask", json={"question": "What is in the doc?"})
        assert resp.status_code == 502
        assert secret not in resp.text
        assert "Traceback" not in resp.text
        assert resp.json() == {"detail": "Upstream retrieval or generation request failed."}
