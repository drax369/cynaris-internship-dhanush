"""Comprehensive unit, serialization, and FastAPI TestClient tests for W4D5."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.app import create_app
from src.sentiment_pipeline import load_saved_sentiment_model, train_and_evaluate_sentiment_models


@pytest.fixture(scope="module")
def trained_w4d5_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Train the full W4D5 sentiment pipeline once inside an isolated temp directory."""
    tmp_dir = tmp_path_factory.mktemp("w4d5_isolated")
    real_csv = Path(__file__).resolve().parents[1] / "data" / "raw" / "sentiment_reviews.csv"
    summary = train_and_evaluate_sentiment_models(base_dir=tmp_dir, raw_csv_path=real_csv)
    assert summary["serialization_parity"]["preds_identical"] is True
    return tmp_dir


def test_sentiment_training_and_serialization_parity(trained_w4d5_dir: Path):
    """Verify LogisticRegression vs RandomForest training, deduplication, and reload prediction parity."""
    model_path = trained_w4d5_dir / "models" / "sentiment_model.pkl"
    reloaded = load_saved_sentiment_model(model_path)

    texts = ["Outstanding quality, loved it!", "Broken garbage, total waste of money."]
    preds = reloaded.predict(texts)
    probs = reloaded.predict_proba(texts)
    assert preds.tolist() == [1, 0]
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_api_health_predict_tabular_and_validation_errors(trained_w4d5_dir: Path, tmp_path: Path):
    """Verify /health, /predict positive/negative/confidence, invalid payloads, and /predict/tabular."""
    app = create_app(
        sentiment_model_path=trained_w4d5_dir / "models" / "sentiment_model.pkl",
        rag_persist_dir=tmp_path / "rag_store",
        use_ollama_if_available=False,
        enable_rag=True,
    )
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        h_body = h.json()
        assert h_body["status"] == "healthy"
        assert h_body["ready"] is True
        assert h_body["sentiment_model"]["loaded"] is True
        assert h_body["rag_service"]["ready"] is True

        pos = client.post("/predict", json={"text": "Best purchase ever, very happy with the quality!"})
        assert pos.status_code == 200
        pos_body = pos.json()
        assert pos_body["sentiment"] == "positive"
        assert 0.5 <= pos_body["confidence"] <= 1.0
        assert "TFIDF" in pos_body["model_id"]

        neg = client.post("/predict", json={"text": "Worst service and defective product, never again."})
        assert neg.status_code == 200
        assert neg.json()["sentiment"] == "negative"

        # Empty / whitespace / invalid payload validation -> HTTP 422
        assert client.post("/predict", json={"text": ""}).status_code == 422
        assert client.post("/predict", json={"text": "   "}).status_code == 422
        assert client.post("/predict", json={}).status_code == 422

        # Separate W4D2 tabular route does not mix schemas
        tab = client.post(
            "/predict/tabular",
            json={"pclass": 1, "sex": "female", "age": 30.0, "sibsp": 0, "parch": 0, "fare": 80.0, "embarked": "C"},
        )
        assert tab.status_code == 200
        assert "survival_probability" in tab.json()


def test_api_query_rag_fallback_and_validation(trained_w4d5_dir: Path, tmp_path: Path):
    """Verify /query structure, metadata filter, offline fallback mode, and invalid top_k handling."""
    app = create_app(
        sentiment_model_path=trained_w4d5_dir / "models" / "sentiment_model.pkl",
        rag_persist_dir=tmp_path / "rag_query",
        use_ollama_if_available=False,
        enable_rag=True,
    )
    with TestClient(app) as client:
        q = client.post(
            "/query",
            json={"question": "Why choose ROC-AUC?", "top_k": 3, "metadata_filter": {"week_id": "W4D3"}},
        )
        assert q.status_code == 200
        body = q.json()
        assert body["generation_mode"] == "extractive_offline_fallback"
        assert len(body["retrieved_sources"]) == 3
        assert len(body["retrieved_metadata"]) == 3
        assert all(m["week_id"] == "W4D3" for m in body["retrieved_metadata"])
        assert "answer" in body and len(body["answer"]) > 10

        # Invalid top_k and blank question -> 422
        assert client.post("/query", json={"question": "Valid?", "top_k": 0}).status_code == 422
        assert client.post("/query", json={"question": "Valid?", "top_k": 50}).status_code == 422
        assert client.post("/query", json={"question": "   ", "top_k": 3}).status_code == 422

        # OpenAPI /docs accessible
        assert client.get("/docs").status_code == 200


def test_api_query_mocked_live_ollama(trained_w4d5_dir: Path, tmp_path: Path):
    """Verify live Ollama branch cleanly formats LLM generation when daemon & chain succeed."""
    app = create_app(
        sentiment_model_path=trained_w4d5_dir / "models" / "sentiment_model.pkl",
        rag_persist_dir=tmp_path / "rag_mock_ollama",
        use_ollama_if_available=True,
        enable_rag=True,
    )
    with TestClient(app) as client:
        rag_svc = app.state.rag_service
        with patch.object(rag_svc, "ollama_reachable", return_value=True), patch.object(
            rag_svc.enhancement, "generate_multi_queries", return_value=(["q1", "q2", "q3"], "mocked_ollama")
        ), patch("src.rag_service.ChatOllama") as mock_chat:
            # Make ChatOllama callable runnable return a grounded mocked answer
            mock_chat.return_value = lambda *args, **kwargs: "ROC-AUC is threshold-independent (rag_metrics_reference.md)."
            resp = client.post("/query", json={"question": "Why choose ROC-AUC?", "top_k": 2})
            assert resp.status_code == 200
            assert resp.json()["generation_mode"] == "ollama_live:llama3.2:latest"
            assert "ROC-AUC" in resp.json()["answer"]


def test_api_model_load_failure_and_shutdown_hygiene(tmp_path: Path):
    """Verify broken model path puts /health into 503 unhealthy state and blocks /predict cleanly."""
    missing_model = tmp_path / "does_not_exist.pkl"
    app = create_app(
        sentiment_model_path=missing_model,
        rag_persist_dir=tmp_path / "rag_broken",
        use_ollama_if_available=False,
        enable_rag=False,
    )
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 503
        body = h.json()
        assert body["status"] == "unhealthy"
        assert body["ready"] is False
        assert body["sentiment_model"]["loaded"] is False
        assert "FileNotFoundError" in body["sentiment_model"]["error"]

        p = client.post("/predict", json={"text": "Good test text"})
        assert p.status_code == 503
        assert "detail" in p.json()
