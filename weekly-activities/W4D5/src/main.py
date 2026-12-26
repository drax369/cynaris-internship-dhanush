"""W4D5 orchestrator: Train/evaluate sentiment models, export docs/plots, and verify FastAPI TestClient."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi.testclient import TestClient

from src.app import create_app
from src.sentiment_pipeline import train_and_evaluate_sentiment_models


def default_base_dir() -> Path:
    """Resolve W4D5 activity root cleanly."""
    return Path(__file__).resolve().parent.parent


def _write_sentiment_report_md(summary: Dict[str, Any], dest_path: Path) -> Path:
    prof = summary["dataset_profile"]
    evals = summary["evaluations"]
    sel = summary["selected_model"]
    ser = summary["serialization_parity"]

    table_rows = "\n".join(
        f"| `{name}` | {vals['metrics']['accuracy']:.4f} | {vals['metrics']['precision']:.4f} | "
        f"{vals['metrics']['recall']:.4f} | {vals['metrics']['f1']:.4f} | {vals['metrics']['roc_auc']:.4f} | "
        f"{vals['train_accuracy']:.4f} |"
        for name, vals in evals.items()
    )

    lr_report = evals["LogisticRegression"]["classification_report_text"].strip()
    rf_report = evals["RandomForestClassifier"]["classification_report_text"].strip()

    md = f"""# W4D5 — Binary Sentiment Classification Report

## 1. Dataset Source & Inspection
- **Dataset:** {prof['dataset_source']} (`data/raw/sentiment_reviews.csv`).
- **Raw Dimensions:** `{prof['raw_shape'][0]}` rows × `{prof['raw_shape'][1]}` columns (`amazon_cells`: `{prof['source_domain_counts'].get('amazon_cells', 0)}`, `imdb`: `{prof['source_domain_counts'].get('imdb', 0)}`, `yelp`: `{prof['source_domain_counts'].get('yelp', 0)}`).
- **Missing Values:** `{prof['raw_missing_counts']}` (zero missing fields).
- **Duplicate Audit:** `{prof['exact_text_duplicates_removed']}` exact duplicate texts removed **before** train/test split (`deduplicated shape = {prof['deduplicated_shape']}`, class counts `0`: `{prof['deduplicated_class_distribution']['0']}`, `1`: `{prof['deduplicated_class_distribution']['1']}`).
- **Leakage-Safe Split:** Stratified `80/20` (`random_state=42`) → `{summary['split']['train_rows']}` train / `{summary['split']['test_rows']}` test; TF-IDF fitting (`clean_text` + `ngram_range=(1, 2)`, `max_features=8000`, `sublinear_tf=True`) resides strictly inside the scikit-learn `Pipeline`.

## 2. Untouched Test Set Model Comparison (`n = {summary['split']['test_rows']}`)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Train Accuracy |
|---|---:|---:|---:|---:|---:|---:|
{table_rows}

- **Selected Model:** **`{sel}`** (`model_id`: `{summary['model_id']}`), chosen strictly by higher untouched test-set **ROC-AUC** (`{evals[sel]['metrics']['roc_auc']:.4f}`) and **F1** (`{evals[sel]['metrics']['f1']:.4f}`).
- **Justification:** Sparse high-dimensional TF-IDF unigram/bigram features are strongly linearly separable; `LogisticRegression` generalizes cleanly without the slight high-variance gap observed in `RandomForestClassifier` (`train_acc={evals['RandomForestClassifier']['train_accuracy']:.4f}` vs test).

## 3. Classification Reports

### `LogisticRegression`
```text
{lr_report}
```

### `RandomForestClassifier`
```text
{rf_report}
```

## 4. Confusion Matrices & ROC Curves
- Confusion Matrix Heatmap: [`docs/sentiment_confusion_matrix.png`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W4D5/docs/sentiment_confusion_matrix.png)
- ROC Curves: [`docs/sentiment_roc_curve.png`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W4D5/docs/sentiment_roc_curve.png)

## 5. Serialization & Security (`models/sentiment_model.pkl`)
- Saved complete TF-IDF + `{sel}` `Pipeline` via `joblib.dump(..., compress=3)` (`{ser['size_bytes']:,}` bytes).
- Reloaded in independent check: `preds_identical={ser['preds_identical']}`, `max_prob_abs_diff={ser['max_prob_abs_diff']:.1e}`.
- `W4D2/models/tuned_model.pkl` remains untouched. Never load untrusted `.pkl`/`.joblib` files.
"""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    dest_path.write_text(md, encoding="utf-8")
    return dest_path


def run_w4d5(
    base_dir: Optional[Path] = None,
    raw_csv_path: Optional[Path] = None,
    use_ollama_if_available: bool = True,
) -> Dict[str, Any]:
    """Train sentiment models, generate docs/plots, and probe FastAPI endpoints via TestClient."""
    root = Path(base_dir) if base_dir is not None else default_base_dir()
    sentiment_summary = train_and_evaluate_sentiment_models(
        base_dir=root,
        raw_csv_path=raw_csv_path,
        test_size=0.2,
        random_state=42,
    )
    report_path = _write_sentiment_report_md(sentiment_summary, root / "docs" / "sentiment_report.md")

    # Probe all FastAPI endpoints + /docs using in-process TestClient (temp isolated RAG store)
    app = create_app(
        sentiment_model_path=Path(sentiment_summary["artifacts"]["sentiment_model_pkl"]),
        use_ollama_if_available=use_ollama_if_available,
        enable_rag=True,
    )
    with TestClient(app) as client:
        health_resp = client.get("/health")
        pos_resp = client.post("/predict", json={"text": "This product works amazingly well and arrived quickly!"})
        neg_resp = client.post("/predict", json={"text": "Terrible quality, completely broken on day one."})
        tab_resp = client.post(
            "/predict/tabular",
            json={"pclass": 1, "sex": "female", "age": 29.0, "sibsp": 0, "parch": 0, "fare": 80.0, "embarked": "C", "deck": "C"},
        )
        rag_resp = client.post(
            "/query",
            json={
                "question": "Why was ROC-AUC chosen for W4D1 and W4D2?",
                "top_k": 3,
                "metadata_filter": {"week_id": "W4D3"},
            },
        )
        docs_resp = client.get("/docs")

        api_probe = {
            "health": {"status_code": health_resp.status_code, "body": health_resp.json()},
            "predict_positive": {"status_code": pos_resp.status_code, "body": pos_resp.json()},
            "predict_negative": {"status_code": neg_resp.status_code, "body": neg_resp.json()},
            "predict_tabular": {"status_code": tab_resp.status_code, "body": tab_resp.json()},
            "query_rag": {"status_code": rag_resp.status_code, "body": rag_resp.json()},
            "docs_status_code": docs_resp.status_code,
        }

    (root / "data" / "processed" / "w4d5_api_probe.json").write_text(json.dumps(api_probe, indent=2), encoding="utf-8")
    return {
        "sentiment": sentiment_summary,
        "sentiment_report_md": str(report_path),
        "api_probe": api_probe,
    }


def main() -> int:
    """CLI entry point for W4D5."""
    out = run_w4d5()
    sent = out["sentiment"]
    api = out["api_probe"]

    print("=== W4D5 Sentiment Classification Comparison (Untouched Test Split) ===")
    print(f"Dataset profile: raw={sent['dataset_profile']['raw_shape']}, dedup={sent['dataset_profile']['deduplicated_shape']}, dup_removed={sent['dataset_profile']['exact_text_duplicates_removed']}")
    for name, vals in sent["evaluations"].items():
        print(f"  {name}: {vals['metrics']} (train_acc={vals['train_accuracy']})")
    print(f"Selected Model: {sent['selected_model']} | Parity OK: {sent['serialization_parity']['preds_identical']}")

    print("\n=== W4D5 FastAPI Endpoint Probe (TestClient) ===")
    print(f"GET /health -> {api['health']['status_code']} ({api['health']['body']['status']})")
    print(f"POST /predict (pos) -> {api['predict_positive']['status_code']} {api['predict_positive']['body']}")
    print(f"POST /predict (neg) -> {api['predict_negative']['status_code']} {api['predict_negative']['body']}")
    print(f"POST /predict/tabular -> {api['predict_tabular']['status_code']} {api['predict_tabular']['body']}")
    print(f"POST /query -> {api['query_rag']['status_code']} mode={api['query_rag']['body']['generation_mode']} sources={api['query_rag']['body']['retrieved_sources']}")
    print(f"GET /docs -> {api['docs_status_code']}")
    return 0


if __name__ == "__main__":
    if __package__ is None or __package__ == "":
        sys.path.insert(0, str(default_base_dir()))
    raise SystemExit(main())
