"""Automated validation suite for W4D2 Hyperparameter Tuning."""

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

from src.tuning import _import_w2d5_preprocessing, get_search_spaces, load_tuned_model, resolve_sibling_paths

DEFAULT_BASE_DIR = Path(__file__).resolve().parent.parent


def _run_check(name: str, fn: Callable[[], str]) -> Tuple[str, bool, str]:
    try:
        return name, True, fn()
    except Exception as exc:
        return name, False, f"{type(exc).__name__}: {exc}"


def validate_search_spaces() -> str:
    spaces = get_search_spaces()
    for est_name, grid in spaces.items():
        if not (3 <= len(grid) <= 5):
            raise AssertionError(f"{est_name} parameter count {len(grid)} not in [3, 5].")
        for p_name, vals in grid.items():
            if not (2 <= len(vals) <= 3):
                raise AssertionError(f"{est_name}.{p_name} candidate count {len(vals)} not in [2, 3].")
    return f"estimators={list(spaces.keys())}, 4 params each (2-3 candidates)"


def validate_tuning_results_csv(base_dir: Path) -> str:
    df = pd.read_csv(base_dir / "models" / "tuning_results.csv")
    if len(df) != 40:
        raise AssertionError(f"Expected 40 search trials (20 LR + 20 RF), got {len(df)}")
    if set(df["estimator"]) != {"LogisticRegression", "RandomForestClassifier"}:
        raise AssertionError(f"Unexpected estimators: {set(df['estimator'])}")
    return f"rows={len(df)}, top_auc={df['mean_cv_roc_auc'].max():.4f}"


def validate_tuned_model_pickle(base_dir: Path) -> str:
    model = load_tuned_model(base_dir / "models" / "tuned_model.pkl")
    _, _, _, load_titanic_dataset = _import_w2d5_preprocessing()
    raw_df = load_titanic_dataset(resolve_sibling_paths()["w2d5"] / "data" / "raw" / "titanic.csv").head(5).drop(columns=["survived"]).copy()
    raw_df.loc[raw_df.index[0], "embarked"] = "UNSEEN_HARBOR"
    raw_df.loc[raw_df.index[1], "age"] = np.nan
    preds = model.predict(raw_df)
    probs = model.predict_proba(raw_df)[:, 1]
    if preds.shape != (5,) or np.isnan(probs).any():
        raise AssertionError("Reloaded tuned_model.pkl failed raw DataFrame prediction.")
    return f"loaded {type(model).__name__}, raw_df_unseen=(5,), clf={type(model.named_steps['classifier']).__name__}"


def validate_results_csv(base_dir: Path) -> str:
    df = pd.read_csv(base_dir / "models" / "results.csv")
    if list(df.columns) != ["model_name", "metric_name", "score", "date"]:
        raise AssertionError(f"Invalid results.csv schema: {list(df.columns)}")
    if df.duplicated(subset=["model_name", "metric_name"]).any():
        raise AssertionError("Duplicate entries in results.csv.")
    for required_model in ("W4D2_LogisticRegression_Tuned", "W4D2_RandomForest_Tuned"):
        if not (df["model_name"] == required_model).any():
            raise AssertionError(f"Missing {required_model} in results.csv.")
    return f"rows={len(df)}, models={df['model_name'].nunique()}, duplicates=0"


def validate_model_card(base_dir: Path) -> str:
    text = (base_dir / "models" / "model_card.md").read_text(encoding="utf-8")
    summary = json.loads((base_dir / "data" / "processed" / "w4d2_tuning_summary.json").read_text(encoding="utf-8"))
    winner = summary["selected_winner"]
    required = [winner, "models/tuned_model.pkl", "Limitations", "RandomizedSearchCV", "0.8465", "0.8592"]
    missing = [tok for tok in required if tok not in text]
    if missing:
        raise AssertionError(f"Model card missing verified details: {missing}")
    return f"bytes={len(text)}, lines={len(text.splitlines())}, winner={winner}"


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
        ("Parameter Search Spaces (3-5 params, 2-3 vals)", validate_search_spaces),
        ("Tuning Results CSV (40 Trials)", lambda: validate_tuning_results_csv(root)),
        ("Serialized tuned_model.pkl Raw-Input Contract", lambda: validate_tuned_model_pickle(root)),
        ("Cumulative Results CSV (No Duplicates)", lambda: validate_results_csv(root)),
        ("Model Card Consistency", lambda: validate_model_card(root)),
        ("Plot: w4d2_tuning_comparison.png", lambda: validate_plot(root / "evidence" / "plots" / "w4d2_tuning_comparison.png")),
        ("Notebook Integrity", lambda: validate_notebook(root / "notebooks" / "hyperparameter_tuning.ipynb", execute=execute_notebook)),
    ]
    print("=" * 72)
    print("RUNNING W4D2 AUTOMATED VALIDATION SUITE")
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
