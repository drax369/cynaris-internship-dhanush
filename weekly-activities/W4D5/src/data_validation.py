"""Automated validation suite for W4D5 Sentiment Capstone + FastAPI Serving."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import nbformat
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from nbclient import NotebookClient
from PIL import Image

from src.app import create_app
from src.sentiment_pipeline import load_saved_sentiment_model

DEFAULT_BASE_DIR = Path(__file__).resolve().parent.parent


def _run_check(name: str, fn: Callable[[], str]) -> Tuple[str, bool, str]:
    try:
        return name, True, fn()
    except Exception as exc:
        return name, False, f"{type(exc).__name__}: {exc}"


def validate_sentiment_summary(base_dir: Path) -> str:
    data = json.loads((base_dir / "data" / "processed" / "w4d5_sentiment_summary.json").read_text(encoding="utf-8"))
    if data["dataset_profile"]["raw_shape"] != [3000, 3]:
        raise AssertionError(f"Unexpected raw shape: {data['dataset_profile']['raw_shape']}")
    if not data["serialization_parity"]["preds_identical"]:
        raise AssertionError("Serialization parity failed.")
    sel = data["selected_model"]
    auc_val = data["evaluations"][sel]["metrics"]["roc_auc"]
    return f"selected={sel}, AUC={auc_val:.4f}, dedup_rows={data['dataset_profile']['deduplicated_shape'][0]}"


def validate_sentiment_pickle_reload(base_dir: Path) -> str:
    pipe = load_saved_sentiment_model(base_dir / "models" / "sentiment_model.pkl")
    preds = pipe.predict(["Great product!", "Awful experience."])
    probs = pipe.predict_proba(["Great product!", "Awful experience."])
    if preds.shape != (2,) or probs.shape != (2, 2):
        raise AssertionError("Unexpected reloaded sentiment prediction shapes.")
    return f"reloaded OK, preds={preds.tolist()}"


def validate_comparison_csv(base_dir: Path) -> str:
    df = pd.read_csv(base_dir / "models" / "sentiment_comparison.csv")
    if set(df["model"]) != {"LogisticRegression", "RandomForestClassifier"}:
        raise AssertionError(f"Unexpected comparison models: {set(df['model'])}")
    return f"rows={len(df)}, top_auc={df['roc_auc'].max():.4f}"


def validate_plot(plot_path: Path) -> str:
    with Image.open(plot_path) as img:
        img.verify()
    with Image.open(plot_path) as img:
        arr = np.asarray(img.convert("RGB"), dtype=float)
        if arr.size == 0 or float(arr.std()) <= 0.0:
            raise AssertionError(f"Blank plot: {plot_path}")
        return f"{plot_path.name} ({img.width}x{img.height}, {plot_path.stat().st_size:,} bytes)"


def validate_api_live_testclient(base_dir: Path) -> str:
    app = create_app(
        sentiment_model_path=base_dir / "models" / "sentiment_model.pkl",
        use_ollama_if_available=False,
        enable_rag=True,
    )
    with TestClient(app) as client:
        h = client.get("/health")
        p = client.post("/predict", json={"text": "Fantastic customer support!"})
        q = client.post("/query", json={"question": "Why choose ROC-AUC?", "top_k": 2})
        d = client.get("/docs")
        for r in (h, p, q, d):
            if r.status_code != 200:
                raise AssertionError(f"Endpoint {r.url} returned {r.status_code}: {r.text}")
    return "/health=200, /predict=200, /query=200, /docs=200"


def validate_notebook(nb_path: Path, execute: bool = False) -> str:
    nb = nbformat.read(nb_path, as_version=4)
    if execute:
        NotebookClient(nb, timeout=180, kernel_name="python3", resources={"metadata": {"path": str(nb_path.parent)}}).execute()
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    for idx, cell in enumerate(code_cells, start=1):
        if cell.get("execution_count") is None:
            raise AssertionError(f"Cell {idx} unexecuted.")
        for out in cell.get("outputs", []):
            if out.get("output_type") == "error":
                raise AssertionError(f"Cell {idx} error: {out.get('ename')}: {out.get('evalue')}")
    mode = "live executed" if execute else "saved outputs"
    return f"{len(nb.cells)} cells, {len(code_cells)} code cells, errors=0, mode={mode}"


def run_validation(base_dir: Optional[Path] = None, execute_notebook: bool = False) -> int:
    root = Path(base_dir) if base_dir is not None else DEFAULT_BASE_DIR
    checks: List[Tuple[str, Callable[[], str]]] = [
        ("Sentiment Summary JSON & Parity", lambda: validate_sentiment_summary(root)),
        ("Sentiment Pickle Reload", lambda: validate_sentiment_pickle_reload(root)),
        ("Sentiment Model Comparison CSV", lambda: validate_comparison_csv(root)),
        ("Plot: docs/sentiment_confusion_matrix.png", lambda: validate_plot(root / "docs" / "sentiment_confusion_matrix.png")),
        ("Plot: docs/sentiment_roc_curve.png", lambda: validate_plot(root / "docs" / "sentiment_roc_curve.png")),
        ("FastAPI TestClient Endpoints & /docs", lambda: validate_api_live_testclient(root)),
        ("Notebook Integrity", lambda: validate_notebook(root / "notebooks" / "sentiment_and_api_capstone.ipynb", execute=execute_notebook)),
    ]
    print("=" * 72)
    print("RUNNING W4D5 AUTOMATED VALIDATION SUITE")
    print("=" * 72)
    failed = 0
    for idx, (label, fn) in enumerate(checks, start=1):
        name, ok, detail = _run_check(label, fn)
        print(f"{'[PASSED]' if ok else '[FAILED]'} Test {idx}: {name}: {detail}")
        if not ok:
            failed += 1
    print("-" * 72)
    print(f"Total: {len(checks)} | Passed: {len(checks) - failed} | Failed: {failed}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute-notebook", action="store_true")
    args = parser.parse_args()
    raise SystemExit(run_validation(execute_notebook=args.execute_notebook))
