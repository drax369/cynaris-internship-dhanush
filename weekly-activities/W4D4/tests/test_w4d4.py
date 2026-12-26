"""Unit and integration tests for W4D4 Enhancement Day 1 Skeleton."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.enhancement import Enhancement, _resolve_repo_paths
from src.main import run_w4d4_smoke_test


def test_enhancement_init_and_invalid_model_path():
    """Verify default model loading works and invalid explicit model paths raise FileNotFoundError."""
    enh = Enhancement(model_path="models/tuned_model.pkl")
    status = enh.evaluate()
    assert status["model_loaded"] is True
    assert status["model_class"] == "Pipeline"
    assert status["final_estimator"] == "RandomForestClassifier"
    assert len(status["todos_pending"]) >= 2

    with pytest.raises(FileNotFoundError):
        Enhancement(model_path="does_not_exist/invalid_model.pkl")


def test_preprocess_and_tabular_backward_compatibility():
    """Verify preprocess() validates raw Titanic DataFrames and produces W4D2-compatible predictions."""
    enh = Enhancement(model_path="models/tuned_model.pkl")
    paths = _resolve_repo_paths()
    df = pd.read_csv(paths["w2d5"] / "data" / "raw" / "titanic.csv").head(6)

    X_clean = enh.preprocess(df)
    assert "survived" not in X_clean.columns
    out = enh.run(df)
    assert out["mode"] == "tabular_prediction"
    assert out["n_records"] == 6
    assert len(out["predictions"]) == 6

    with pytest.raises(ValueError):
        enh.preprocess(df.drop(columns=["pclass"]))
    with pytest.raises(ValueError):
        enh.preprocess(pd.DataFrame())


def test_metadata_filter_validation_and_retrieval(tmp_path: Path):
    """Verify metadata filtering restricts chunks to matching metadata and validates schema keys."""
    enh = Enhancement(model_path="models/tuned_model.pkl")
    enh.initialize_rag_index(persist_dir=tmp_path / "chroma_day1")

    with pytest.raises(ValueError, match="Unsupported metadata filter"):
        enh.validate_metadata_filter({"unknown_field": "foo"})

    res = enh.run(
        "What holdout ROC-AUC did RandomForest achieve?",
        metadata_filter={"week_id": "W4D2"},
        top_k=3,
        use_ollama_if_available=False,
    )
    assert res["mode"] == "rag_day1_skeleton"
    assert res["filter_fallback_applied"] is False
    assert all(w == "W4D2" for w in res["retrieved_week_ids"])
    enh.close_rag_index()


def test_multi_query_generation_and_empty_filter_fallback(tmp_path: Path):
    """Verify multi-query offline fallback produces unique queries and empty filters fall back safely."""
    enh = Enhancement(model_path="models/tuned_model.pkl")
    enh.initialize_rag_index(persist_dir=tmp_path / "chroma_fallback")

    queries, mode = enh.generate_multi_queries("ROC-AUC justification", n_variants=3, use_ollama_if_available=False)
    assert len(queries) == 3
    assert mode == "deterministic_offline_fallback"

    res = enh.run(
        "ROC-AUC optimization metric",
        metadata_filter={"week_id": "NO_SUCH_WEEK"},
        top_k=2,
        use_ollama_if_available=False,
    )
    assert res["filter_fallback_applied"] is True
    assert len(res["retrieved_sources"]) == 2
    enh.close_rag_index()


def test_smoke_test_and_w4d3_compatibility_isolated(tmp_path: Path):
    """Run full Day 1 smoke test into tmp_path verifying both Day 1 and W4D3 RAG functionality."""
    summary = run_w4d4_smoke_test(base_dir=tmp_path, use_ollama_if_available=False)
    assert summary["model_class"] == "Pipeline"
    assert summary["rag_day1_chunks_indexed"] > 0
    assert summary["w4d3_backward_compatibility"]["chunks_reloaded"] > 0
    assert (tmp_path / "data" / "processed" / "w4d4_summary.json").exists()
