"""Automated validation suite for W4D1 Cross-Validation & Learning Curves."""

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

from src.cv_evaluation import load_project_dataset, load_w3d4_best_model

DEFAULT_BASE_DIR = Path(__file__).resolve().parent.parent


def _run_check(name: str, fn: Callable[[], str]) -> Tuple[str, bool, str]:
    try:
        return name, True, fn()
    except Exception as exc:
        return name, False, f"{type(exc).__name__}: {exc}"


def validate_w3d4_model_contract() -> str:
    pipe = load_w3d4_best_model()
    df = load_project_dataset().head(5).drop(columns=["survived"]).copy()
    preds = pipe.predict(df)
    probs = pipe.predict_proba(df)[:, 1]
    if len(preds) != 5 or np.isnan(probs).any():
        raise AssertionError("Loaded W3D4 best_model.pkl failed raw DataFrame prediction.")
    return f"Pipeline steps={list(pipe.named_steps.keys())}, raw_df_preds={preds.shape}"


def validate_cv_summary_json(base_dir: Path) -> str:
    summary = json.loads((base_dir / "data" / "processed" / "w4d1_cv_summary.json").read_text(encoding="utf-8"))
    if summary["train_rows"] != 712 or summary["untouched_holdout_rows"] != 179:
        raise AssertionError("Unexpected train/holdout split sizes.")
    folds = summary["fold_scores"]
    if len(folds["accuracy"]) != 5 or len(folds["roc_auc"]) != 5:
        raise AssertionError("Expected 5 fold accuracy and ROC-AUC scores.")
    lc = summary["learning_curve"]
    if len(lc["train_sizes"]) != 8 or len(lc["val_acc_mean"]) != 8:
        raise AssertionError(f"Expected 8 learning curve sizes, got {len(lc['train_sizes'])}")
    cv_s = summary["cv_summary"]
    return f"5-fold acc={cv_s['cv_accuracy_mean']:.4f}±{cv_s['cv_accuracy_std']:.4f}, roc_auc={cv_s['cv_roc_auc_mean']:.4f}, 8 lc_sizes"


def validate_results_csv(base_dir: Path) -> str:
    df = pd.read_csv(base_dir / "models" / "results.csv")
    if list(df.columns) != ["model_name", "metric_name", "score", "date"]:
        raise AssertionError(f"Invalid results.csv schema: {list(df.columns)}")
    if df.duplicated(subset=["model_name", "metric_name"]).any():
        raise AssertionError("Duplicate (model_name, metric_name) entries found in results.csv.")
    w4_rows = df[df["model_name"] == "LogisticRegression_BestModel_5Fold_CV"]
    expected_metrics = {"cv_accuracy", "cv_roc_auc", "cv_precision", "cv_recall", "cv_f1"}
    if set(w4_rows["metric_name"]) != expected_metrics:
        raise AssertionError(f"Missing W4D1 CV metrics: {expected_metrics - set(w4_rows['metric_name'])}")
    return f"rows={len(df)}, unique_models={df['model_name'].nunique()}, duplicates=0"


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
        ("W3D4 Best Model Pipeline Contract", validate_w3d4_model_contract),
        ("W4D1 CV & 8-Size Learning Curve JSON", lambda: validate_cv_summary_json(root)),
        ("Cumulative Results CSV (No Duplicates)", lambda: validate_results_csv(root)),
        ("Plot: models/learning_curve.png", lambda: validate_plot(root / "models" / "learning_curve.png")),
        ("Plot: evidence/plots/learning_curve.png", lambda: validate_plot(root / "evidence" / "plots" / "learning_curve.png")),
        ("Plot: evidence/plots/w4d1_cv_metrics_and_curves.png", lambda: validate_plot(root / "evidence" / "plots" / "w4d1_cv_metrics_and_curves.png")),
        ("Notebook Integrity", lambda: validate_notebook(root / "notebooks" / "cv_learning_curves_metrics.ipynb", execute=execute_notebook)),
    ]
    print("=" * 72)
    print("RUNNING W4D1 AUTOMATED VALIDATION SUITE")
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
