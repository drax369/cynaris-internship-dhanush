"""Unit and integration tests for W4D3 Serialization, Evaluation & LangChain/ChromaDB RAG."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

from src.model_evaluation import evaluate_tuned_model_on_holdout, save_confusion_matrix_plot
from src.rag_pipeline import build_and_persist_chroma, chunk_documents, load_metric_corpus, query_rag_pipeline, run_rag_smoke_test
from src.serialization_demo import _ensure_w2d5_importable, demonstrate_serialization, load_w4d2_tuned_model, resolve_sibling_paths


def test_serialization_save_load_and_prediction_equivalence(tmp_path: Path):
    """Verify joblib and stdlib pickle preserve predictions and probabilities identically."""
    w2d5_root, target_col, load_titanic_dataset = _ensure_w2d5_importable()
    raw_df = load_titanic_dataset(w2d5_root / "data" / "raw" / "titanic.csv")
    _, test_df = train_test_split(raw_df, test_size=0.2, random_state=42, stratify=raw_df[target_col])
    X_sample = test_df.drop(columns=[target_col]).head(20).copy()

    model = load_w4d2_tuned_model()
    source_path = resolve_sibling_paths()["w4d2"] / "models" / "tuned_model.pkl"
    res = demonstrate_serialization(model, X_sample, tmp_path / "serial", source_path)

    assert "pickle protocol" in res["source_artifact"]["detected_format"]
    assert len(res["comparisons"]) == 3
    for row in res["comparisons"]:
        assert row["preds_identical"] is True
        assert row["probs_close"] is True
        assert row["max_prob_abs_diff"] < 1e-12


def test_holdout_metrics_confusion_matrix_and_no_leakage(tmp_path: Path):
    """Verify holdout metrics, confusion matrix arithmetic, PNG creation, and zero test refitting."""
    w2d5_root, target_col, load_titanic_dataset = _ensure_w2d5_importable()
    raw_df = load_titanic_dataset(w2d5_root / "data" / "raw" / "titanic.csv")
    model = load_w4d2_tuned_model()

    eval_res = evaluate_tuned_model_on_holdout(raw_df, model, target_col=target_col)
    cm = eval_res["confusion_matrix"]
    assert cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"] == 179
    m = eval_res["metrics"]
    expected_acc = round((cm["tn"] + cm["tp"]) / 179, 4)
    assert m["accuracy"] == pytest.approx(expected_acc, abs=1e-4)

    # Confirm train rows were never refitted during evaluation by permuting/mutating train rows only
    train_df, _ = train_test_split(raw_df, test_size=0.2, random_state=42, stratify=raw_df[target_col])
    mutated = raw_df.copy()
    mutated.loc[train_df.index, "fare"] = 999999.0
    eval_mut = evaluate_tuned_model_on_holdout(mutated, model, target_col=target_col)
    assert eval_mut["metrics"] == eval_res["metrics"]

    cm_png = save_confusion_matrix_plot(eval_res, tmp_path / "confusion_matrix.png")
    with Image.open(cm_png) as img:
        assert img.width > 0 and img.height > 0


def test_rag_ingestion_chunking_chroma_persistence_and_smoke_test(tmp_path: Path):
    """Verify LangChain ingestion/chunking, ChromaDB persistence across reload, and offline-safe RAG smoke test."""
    doc_a = tmp_path / "metrics_a.md"
    doc_a.write_text(
        "# Metric Selection\n\nROC-AUC measures threshold-independent ranking across binary classes.\n"
        "Precision prevents false alarms while recall captures positives.",
        encoding="utf-8",
    )
    doc_b = tmp_path / "metrics_b.md"
    doc_b.write_text(
        "# Model Comparison\n\nThe W4D2 tuned RandomForest reached 0.8300 holdout ROC-AUC vs LogisticRegression 0.8465.",
        encoding="utf-8",
    )

    smoke = run_rag_smoke_test(
        corpus_paths=[doc_a, doc_b],
        persist_dir=tmp_path / "chroma_persist",
        use_ollama_if_available=False,
    )
    assert smoke["documents_ingested"] == 2
    assert smoke["chunks_created"] >= 2
    assert smoke["chunk_count_reloaded"] == smoke["chunk_count_stored"]
    assert len(smoke["queries"]) == 2
    for q_res in smoke["queries"]:
        assert q_res["answer"].strip() != ""
        assert len(q_res["retrieved_sources"]) >= 1
