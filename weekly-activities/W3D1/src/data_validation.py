"""Automated validation suite for W3D1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable, List, Optional, Tuple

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


def validate_regression_comparison(base_dir: Path) -> str:
    csv_path = base_dir / "data" / "processed" / "diabetes_regression_comparison.csv"
    df = pd.read_csv(csv_path)
    expected_models = {"LinearRegression", "Ridge(alpha=1.0)", "Lasso(alpha=0.1)"}
    if set(df["model"]) != expected_models:
        raise AssertionError(f"Expected models {expected_models}, got {set(df['model'])}")
    for col in ("mse", "rmse", "mae", "r2"):
        if df[col].isna().any():
            raise AssertionError(f"NaN values in {col}")
    return f"{len(df)} models verified, OLS R2={df.loc[df['model']=='LinearRegression', 'r2'].iloc[0]}"


def validate_linear_predictions(base_dir: Path) -> str:
    pred_path = base_dir / "models" / "linear_predictions.csv"
    df = pd.read_csv(pred_path)
    if len(df) != 179:
        raise AssertionError(f"Expected 179 holdout predictions, got {len(df)}")
    required = {"actual_survived", "predicted_survived", "predicted_prob_survived"}
    if not required.issubset(df.columns):
        raise AssertionError(f"Missing columns: {required - set(df.columns)}")
    if not ((df["predicted_prob_survived"] >= 0.0).all() and (df["predicted_prob_survived"] <= 1.0).all()):
        raise AssertionError("Predicted probabilities out of [0, 1].")
    return f"{len(df)} predictions verified, probabilities in [0, 1]"


def validate_results_csv(base_dir: Path) -> str:
    res_path = base_dir / "models" / "results.csv"
    df = pd.read_csv(res_path)
    if list(df.columns) != ["model_name", "metric_name", "score", "date"]:
        raise AssertionError(f"Unexpected schema: {list(df.columns)}")
    if not (df["model_name"] == "LogisticRegression_Baseline").any():
        raise AssertionError("Missing LogisticRegression_Baseline row.")
    roc_row = df[(df["model_name"] == "LogisticRegression_Baseline") & (df["metric_name"] == "roc_auc")]
    acc_row = df[(df["model_name"] == "LogisticRegression_Baseline") & (df["metric_name"] == "accuracy")]
    if roc_row.empty or acc_row.empty:
        raise AssertionError("Expected roc_auc and accuracy rows in results.csv")
    return f"rows={len(df)}, roc_auc={float(roc_row['score'].iloc[0]):.4f}, accuracy={float(acc_row['score'].iloc[0]):.4f}"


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
        ("Diabetes Regression Comparison", lambda: validate_regression_comparison(root)),
        ("Titanic Linear Predictions CSV", lambda: validate_linear_predictions(root)),
        ("Week 3 Results CSV Schema", lambda: validate_results_csv(root)),
        ("W3D1 Summary JSON", lambda: json.loads((root / "data" / "processed" / "w3d1_summary.json").read_text(encoding="utf-8"))["project_task_baseline"]["target_column"]),
        ("Plot: w3d1_predicted_vs_actual.png", lambda: validate_plot(root / "evidence" / "plots" / "w3d1_predicted_vs_actual.png")),
        ("Plot: w3d1_residuals_comparison.png", lambda: validate_plot(root / "evidence" / "plots" / "w3d1_residuals_comparison.png")),
        ("Notebook Integrity", lambda: validate_notebook(root / "notebooks" / "linear_regression_and_baseline.ipynb", execute=execute_notebook)),
    ]
    print("=" * 72)
    print("RUNNING W3D1 AUTOMATED VALIDATION SUITE")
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
