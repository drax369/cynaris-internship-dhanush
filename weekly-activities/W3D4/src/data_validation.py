"""Automated validation suite for W3D4."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import joblib
import nbformat
import numpy as np
import pandas as pd
from nbclient import NotebookClient
from PIL import Image

DEFAULT_BASE_DIR = Path(__file__).resolve().parent.parent


def _run_check(name: str, fn: Callable[[], str]) -> Tuple[str, bool, str]:
    try:
        return name, True, fn()
    except Exception as exc:
        return name, False, f"{type(exc).__name__}: {exc}"


def validate_results_csv(base_dir: Path) -> str:
    df = pd.read_csv(base_dir / "models" / "results.csv")
    if list(df.columns) != ["model_name", "metric_name", "score", "date"]:
        raise AssertionError(f"Bad schema: {list(df.columns)}")
    expected = {
        "LogisticRegression_Baseline",
        "RandomForestClassifier",
        "DecisionTreeClassifier_max_depth_5",
        "SVC_RBF_Scaled",
        "KNN_k7_Scaled",
    }
    if not expected.issubset(set(df["model_name"])):
        raise AssertionError(f"Missing expected models: {expected - set(df['model_name'])}")
    return f"rows={len(df)}, models={len(set(df['model_name']))}"


def validate_best_model_joblib(base_dir: Path) -> str:
    if str(base_dir) not in sys.path:
        sys.path.insert(0, str(base_dir))
    model_path = base_dir / "models" / "best_model.pkl"
    model = joblib.load(model_path)

    raw_csv = base_dir.parent / "W2D5" / "data" / "raw" / "titanic.csv"
    sample = pd.read_csv(raw_csv).head(5).copy()
    sample.loc[sample.index[0], "embarked"] = "UNSEEN_PORT"
    sample.loc[sample.index[1], "age"] = np.nan

    preds = model.predict(sample)
    probs = model.predict_proba(sample)[:, 1]
    if len(preds) != 5 or np.isnan(probs).any():
        raise AssertionError("Reloaded best_model.pkl failed prediction parity.")
    return f"loaded {type(model).__name__}, raw_predict shape={preds.shape}, probs_ok=True"


def validate_model_card(base_dir: Path) -> str:
    text = (base_dir / "models" / "model_card.md").read_text(encoding="utf-8")
    for token in ("models/best_model.pkl", "roc_auc", "Known Limitations"):
        if token.lower() not in text.lower():
            raise AssertionError(f"Model card missing section/detail: {token}")
    return f"bytes={len(text)}, lines={len(text.splitlines())}"


def validate_plot(plot_path: Path) -> str:
    with Image.open(plot_path) as img:
        img.verify()
    with Image.open(plot_path) as img:
        arr = np.asarray(img.convert("RGB"), dtype=float)
        if arr.size == 0 or float(arr.std()) <= 0.0:
            raise AssertionError(f"Blank plot: {plot_path}")
        return f"{plot_path.name} ({img.width}x{img.height}, {plot_path.stat().st_size:,} bytes)"


def validate_notebook(nb_path: Path, execute: bool = False) -> str:
    nb = nbformat.read(nb_path, as_version=4)
    if execute:
        NotebookClient(nb, timeout=120, kernel_name="python3", resources={"metadata": {"path": str(nb_path.parent)}}).execute()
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
        ("All 5 Models in Results CSV", lambda: validate_results_csv(root)),
        ("Joblib End-to-End Pipeline Load & Raw Predict", lambda: validate_best_model_joblib(root)),
        ("Model Card Completeness", lambda: validate_model_card(root)),
        ("Summary JSON", lambda: json.loads((root / "data" / "processed" / "w3d4_summary.json").read_text(encoding="utf-8"))["project_task"]["selected_best_model"]),
        ("Plot: w3d4_svm_knn_scaling_impact.png", lambda: validate_plot(root / "evidence" / "plots" / "w3d4_svm_knn_scaling_impact.png")),
        ("Notebook Integrity", lambda: validate_notebook(root / "notebooks" / "svm_knn_and_final_model.ipynb", execute=execute_notebook)),
    ]
    print("=" * 72)
    print("RUNNING W3D4 AUTOMATED VALIDATION SUITE")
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
