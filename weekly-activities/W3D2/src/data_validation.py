"""Automated validation suite for W3D2."""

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


def validate_scored_records(base_dir: Path) -> str:
    df = pd.read_csv(base_dir / "data" / "scored_records.csv")
    if len(df) != 179:
        raise AssertionError(f"Expected 179 rows, got {len(df)}")
    if not {"actual_survived", "predicted_survived", "predicted_prob_survived"}.issubset(df.columns):
        raise AssertionError("Missing required scored_records columns.")
    return f"rows={len(df)}, positive_preds={int(df['predicted_survived'].sum())}"


def validate_results_csv(base_dir: Path) -> str:
    df = pd.read_csv(base_dir / "models" / "results.csv")
    if list(df.columns) != ["model_name", "metric_name", "score", "date"]:
        raise AssertionError(f"Bad schema: {list(df.columns)}")
    models = set(df["model_name"])
    if not {"LogisticRegression_Baseline", "RandomForestClassifier"}.issubset(models):
        raise AssertionError(f"Missing baseline or RF models: {models}")
    return f"rows={len(df)}, models={sorted(models)}"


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
        ("Scored Records CSV", lambda: validate_scored_records(root)),
        ("Cumulative Results CSV", lambda: validate_results_csv(root)),
        ("Summary JSON & Top-5 Features", lambda: str(len(json.loads((root / "data" / "processed" / "w3d2_summary.json").read_text(encoding="utf-8"))["project_task"]["top5_feature_importances"]))),
        ("Plot: w3d2_sigmoid_and_boundaries.png", lambda: validate_plot(root / "evidence" / "plots" / "w3d2_sigmoid_and_boundaries.png")),
        ("Plot: w3d2_confusion_matrices.png", lambda: validate_plot(root / "evidence" / "plots" / "w3d2_confusion_matrices.png")),
        ("Notebook Integrity", lambda: validate_notebook(root / "notebooks" / "classification_and_random_forest.ipynb", execute=execute_notebook)),
    ]
    print("=" * 72)
    print("RUNNING W3D2 AUTOMATED VALIDATION SUITE")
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
