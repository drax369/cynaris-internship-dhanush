"""Automated validation suite for W3D5."""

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


def validate_results_csv(base_dir: Path) -> str:
    df = pd.read_csv(base_dir / "models" / "results.csv")
    if list(df.columns) != ["model_name", "metric_name", "score", "date"]:
        raise AssertionError(f"Bad schema: {list(df.columns)}")
    expected = {"SVC_GridSearchCV_Tuned", "KNN_GridSearchCV_Tuned", "LogisticRegression_Baseline"}
    if not expected.issubset(set(df["model_name"])):
        raise AssertionError(f"Missing expected models: {expected - set(df['model_name'])}")
    return f"rows={len(df)}, models={len(set(df['model_name']))}"


def validate_enhancement_plan(base_dir: Path) -> str:
    text = (base_dir / "docs" / "enhancement_plan.md").read_text(encoding="utf-8")
    required_phrases = [
        "Metadata Filtering",
        "Multi-Query Retrieval",
        "Subtask 1",
        "Subtask 2",
        "Subtask 3",
        "no RAG functionality currently exists",
        "Estimate",
        "Risks & Fallback",
    ]
    missing = [p for p in required_phrases if p.lower() not in text.lower()]
    if missing:
        raise AssertionError(f"Missing sections/phrases in enhancement_plan.md: {missing}")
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
        ("Cumulative Results CSV (Tuned + Untuned)", lambda: validate_results_csv(root)),
        ("Enhancement Plan Document", lambda: validate_enhancement_plan(root)),
        ("Summary JSON", lambda: json.loads((root / "data" / "processed" / "w3d5_summary.json").read_text(encoding="utf-8"))["enhancement_plan"]["best_model_observed"]),
        ("Plot: w3d5_tuned_vs_untuned.png", lambda: validate_plot(root / "evidence" / "plots" / "w3d5_tuned_vs_untuned.png")),
        ("Notebook Integrity", lambda: validate_notebook(root / "notebooks" / "hyperparameter_tuning_and_plan.ipynb", execute=execute_notebook)),
    ]
    print("=" * 72)
    print("RUNNING W3D5 AUTOMATED VALIDATION SUITE")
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
