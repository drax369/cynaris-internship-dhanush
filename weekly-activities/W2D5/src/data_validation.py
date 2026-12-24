"""Automated validation suite for W2D5 End-to-End Titanic Preprocessing Pipeline."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import nbformat
import numpy as np
import pandas as pd
from nbclient import NotebookClient
from PIL import Image

from preprocessing.pipeline import LEAKAGE_COLUMNS, TARGET_COLUMN, preprocess

DEFAULT_BASE_DIR = Path(__file__).resolve().parent.parent


def _run_check(name: str, fn: Callable[[], str]) -> Tuple[str, bool, str]:
    """Execute one validation check and capture its status and message."""
    try:
        detail = fn()
        return name, True, detail
    except Exception as exc:
        return name, False, f"{type(exc).__name__}: {exc}"


def validate_raw_titanic(csv_path: Path) -> str:
    """Verify raw Titanic CSV existence, schema, target presence, and non-emptiness."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing raw dataset: {csv_path}")
    df = pd.read_csv(csv_path)
    if df.shape != (891, 15):
        raise AssertionError(f"Expected shape (891, 15), got {df.shape}")
    if TARGET_COLUMN not in df.columns:
        raise AssertionError(f"Target column '{TARGET_COLUMN}' not found.")
    if df[TARGET_COLUMN].isna().any():
        raise AssertionError("Target column contains missing values.")
    return f"shape={df.shape}, target='{TARGET_COLUMN}' valid"


def validate_processed_outputs(base_dir: Path) -> str:
    """Verify processed train/test CSVs contain zero NaNs and no leakage columns."""
    train_csv = base_dir / "data" / "processed" / "titanic_train_processed.csv"
    test_csv = base_dir / "data" / "processed" / "titanic_test_processed.csv"
    for p in (train_csv, test_csv):
        if not p.exists():
            raise FileNotFoundError(f"Missing processed CSV: {p}")

    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)
    if train_df.isna().sum().sum() != 0 or test_df.isna().sum().sum() != 0:
        raise AssertionError("Processed datasets still contain missing values.")
    if list(train_df.columns) != list(test_df.columns):
        raise AssertionError("Train/test processed column schemas differ.")

    for col in train_df.columns:
        for leak in LEAKAGE_COLUMNS:
            if leak in col.lower():
                raise AssertionError(f"Potential leakage feature present: {col}")

    return (
        f"train={train_df.shape}, test={test_df.shape}, "
        f"nulls=0, schema_match=True"
    )


def validate_summary_json(summary_path: Path) -> str:
    """Validate W2D5 JSON summary structure and leakage audit fields."""
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing summary JSON: {summary_path}")
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    required_keys = {
        "raw_shape",
        "target_column",
        "excluded_leakage_columns",
        "engineered_features",
        "train_shape_processed",
        "test_shape_processed",
        "processed_train_nulls",
        "processed_test_nulls",
        "downstream_logistic_regression_baseline",
    }
    missing = required_keys - set(data.keys())
    if missing:
        raise AssertionError(f"Missing JSON keys: {sorted(missing)}")
    if data["processed_train_nulls"] != 0 or data["processed_test_nulls"] != 0:
        raise AssertionError("JSON reports non-zero nulls after preprocessing.")
    if "alive" not in data["excluded_leakage_columns"]:
        raise AssertionError("'alive' must be recorded as excluded leakage column.")
    metrics = data["downstream_logistic_regression_baseline"]
    return (
        f"CV_acc={metrics['cv_accuracy_mean']:.4f}, "
        f"holdout_acc={metrics['holdout_accuracy']:.4f}, nulls=0"
    )


def validate_pipeline_pickle(base_dir: Path) -> str:
    """Reload serialized pipeline pickle and verify unseen-row transform parity."""
    pkl_path = base_dir / "models" / "titanic_preprocessing_pipeline.pkl"
    if not pkl_path.exists():
        raise FileNotFoundError(f"Missing pipeline pickle: {pkl_path}")
    with pkl_path.open("rb") as handle:
        bundle = pickle.load(handle)

    pipe = bundle["pipeline"]
    raw_df = pd.read_csv(base_dir / "data" / "raw" / "titanic.csv").head(5).copy()
    raw_df.loc[raw_df.index[0], "embarked"] = "UNSEEN_PORT"
    raw_df.loc[raw_df.index[1], "age"] = np.nan

    X_out, y_out = preprocess(raw_df, fitted_pipeline=pipe, fit=False)
    if X_out.isna().sum().sum() != 0:
        raise AssertionError("Reloaded pipeline produced NaN values on unseen/missing row.")
    if len(X_out) != 5 or len(y_out) != 5:
        raise AssertionError(f"Unexpected output sizes: X={len(X_out)}, y={len(y_out)}")
    return f"reloaded OK, unseen_test_shape={X_out.shape}, nulls=0"


def validate_plot(plot_path: Path) -> str:
    """Verify PNG plot file exists, opens with Pillow, and has non-zero pixel variance."""
    if not plot_path.exists():
        raise FileNotFoundError(f"Missing plot: {plot_path}")
    with Image.open(plot_path) as img:
        img.verify()
    with Image.open(plot_path) as img:
        rgb = img.convert("RGB")
        arr = np.asarray(rgb, dtype=float)
        if arr.size == 0 or float(arr.std()) <= 0.0:
            raise AssertionError(f"Blank or invalid image: {plot_path}")
        return f"{plot_path.name} ({img.width}x{img.height}, {plot_path.stat().st_size:,} bytes)"


def validate_notebook(nb_path: Path, execute: bool = False) -> str:
    """Validate notebook structure, execution counts, zero errors, and optional live execution."""
    if not nb_path.exists():
        raise FileNotFoundError(f"Missing notebook: {nb_path}")
    nb = nbformat.read(nb_path, as_version=4)
    if execute:
        client = NotebookClient(
            nb,
            timeout=120,
            kernel_name="python3",
            resources={"metadata": {"path": str(nb_path.parent)}},
        )
        client.execute()

    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    if not code_cells:
        raise AssertionError("Notebook contains no code cells.")
    for idx, cell in enumerate(code_cells, start=1):
        if cell.get("execution_count") is None:
            raise AssertionError(f"Code cell {idx} has not been executed.")
        for output in cell.get("outputs", []):
            if output.get("output_type") == "error":
                raise AssertionError(
                    f"Code cell {idx} error: {output.get('ename')}: {output.get('evalue')}"
                )
    mode = "live executed" if execute else "saved outputs"
    return f"{len(nb.cells)} cells, {len(code_cells)} code cells, errors=0, mode={mode}"


def run_validation(base_dir: Optional[Path] = None, execute_notebook: bool = False) -> Tuple[int, List[Tuple[str, bool, str]]]:
    """Run all W2D5 validation checks and print a structured report."""
    root = Path(base_dir) if base_dir is not None else DEFAULT_BASE_DIR
    checks: List[Tuple[str, Callable[[], str]]] = [
        ("Raw Titanic Dataset Schema", lambda: validate_raw_titanic(root / "data" / "raw" / "titanic.csv")),
        ("Processed Train/Test CSVs", lambda: validate_processed_outputs(root)),
        ("Pipeline Summary JSON & Leakage Audit", lambda: validate_summary_json(root / "data" / "processed" / "titanic_pipeline_summary.json")),
        ("Serialized Pipeline Pickle Round-Trip", lambda: validate_pipeline_pickle(root)),
        ("Plot: titanic_missingness_profile.png", lambda: validate_plot(root / "evidence" / "plots" / "titanic_missingness_profile.png")),
        ("Plot: titanic_engineered_features.png", lambda: validate_plot(root / "evidence" / "plots" / "titanic_engineered_features.png")),
        ("Plot: titanic_numeric_scaling_comparison.png", lambda: validate_plot(root / "evidence" / "plots" / "titanic_numeric_scaling_comparison.png")),
        ("Notebook Integrity", lambda: validate_notebook(root / "notebooks" / "titanic_preprocessing_pipeline.ipynb", execute=execute_notebook)),
    ]

    print("=" * 72)
    print("RUNNING W2D5 AUTOMATED VALIDATION SUITE")
    print("=" * 72)
    results: List[Tuple[str, bool, str]] = []
    for idx, (label, fn) in enumerate(checks, start=1):
        name, passed, detail = _run_check(label, fn)
        results.append((name, passed, detail))
        status = "[PASSED]" if passed else "[FAILED]"
        print(f"{status} Test {idx}: {name}: {detail}")

    passed_count = sum(1 for _, ok, _ in results if ok)
    failed_count = len(results) - passed_count
    print("-" * 72)
    print(f"Total: {len(results)} | Passed: {passed_count} | Failed: {failed_count}")
    return (0 if failed_count == 0 else 1), results


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point for W2D5 automated validation."""
    parser = argparse.ArgumentParser(description="Validate W2D5 Titanic preprocessing artifacts.")
    parser.add_argument(
        "--execute-notebook",
        action="store_true",
        help="Re-execute the notebook via nbclient before verifying cell outputs.",
    )
    args = parser.parse_args(argv)
    exit_code, _ = run_validation(execute_notebook=args.execute_notebook)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
