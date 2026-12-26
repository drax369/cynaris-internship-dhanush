"""Automated validation suite for W3D3."""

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


def validate_rules_txt(base_dir: Path) -> str:
    rules_path = base_dir / "models" / "decision_tree_rules.txt"
    text = rules_path.read_text(encoding="utf-8")
    if len(text.strip()) == 0 or "class:" not in text:
        raise AssertionError("decision_tree_rules.txt missing expected tree rule structure.")
    return f"lines={len(text.splitlines())}, bytes={len(text)}"


def validate_results_csv(base_dir: Path) -> str:
    df = pd.read_csv(base_dir / "models" / "results.csv")
    if list(df.columns) != ["model_name", "metric_name", "score", "date"]:
        raise AssertionError(f"Bad schema: {list(df.columns)}")
    expected_models = {"LogisticRegression_Baseline", "RandomForestClassifier", "DecisionTreeClassifier_max_depth_5"}
    if not expected_models.issubset(set(df["model_name"])):
        raise AssertionError(f"Missing expected models: {expected_models - set(df['model_name'])}")
    return f"rows={len(df)}, models={sorted(set(df['model_name']))}"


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
        ("Decision Tree Rules TXT", lambda: validate_rules_txt(root)),
        ("Cumulative Results CSV", lambda: validate_results_csv(root)),
        ("Summary JSON", lambda: str(json.loads((root / "data" / "processed" / "w3d3_summary.json").read_text(encoding="utf-8"))["project_task"]["tree_depth"])),
        ("Plot: models/feature_importances.png", lambda: validate_plot(root / "models" / "feature_importances.png")),
        ("Plot: evidence/plots/w3d3_impurity_and_overfitting.png", lambda: validate_plot(root / "evidence" / "plots" / "w3d3_impurity_and_overfitting.png")),
        ("Plot: evidence/plots/w3d3_sample_tree.png", lambda: validate_plot(root / "evidence" / "plots" / "w3d3_sample_tree.png")),
        ("Notebook Integrity", lambda: validate_notebook(root / "notebooks" / "decision_trees_and_forests.ipynb", execute=execute_notebook)),
    ]
    print("=" * 72)
    print("RUNNING W3D3 AUTOMATED VALIDATION SUITE")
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
