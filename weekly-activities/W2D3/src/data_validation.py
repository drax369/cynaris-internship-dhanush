"""W2D3 — Automated Artifact, Schema, and Notebook Validation Suite."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import List, Optional, Tuple
import numpy as np
import pandas as pd

_PKG_ROOT = Path(__file__).resolve().parent.parent
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from src.feature_engineering import ENGINEERED_FEATURES

EXPECTED_PLOTS = [
    "engineered_distributions.png",
    "correlation_before_after.png",
    "feature_target_relationships.png",
]


def _verify_png(path: Path) -> Tuple[bool, str]:
    if not path.is_file() or path.stat().st_size < 5000:
        return False, f"Missing or undersized plot: {path}"
    from PIL import Image

    with Image.open(path) as img:
        w, h = img.size
        extrema = img.getextrema()
        has_var = (
            any(a < b for a, b in extrema[:3])
            if isinstance(extrema[0], tuple)
            else extrema[0] < extrema[1]
        )
        if w <= 0 or h <= 0 or not has_var:
            return False, f"Invalid or blank image: {path.name}"
        return True, f"{path.name} ({w}x{h}, {path.stat().st_size:,} bytes)"


def validate_w2d3_artifacts(
    base_dir: Optional[Path] = None,
    include_notebook: bool = True,
    execute_notebook: bool = False,
) -> Tuple[int, int, List[Tuple[str, bool, str]]]:
    """Verify engineered CSVs, zero missingness, finite outputs, JSON report, plots, and notebook."""
    root = Path(base_dir).resolve() if base_dir is not None else _PKG_ROOT
    eng_root = root / "data" / "engineered_dataset.csv"
    eng_proc = root / "data" / "processed" / "engineered_dataset.csv"
    summary_json = root / "data" / "processed" / "feature_engineering_summary.json"
    plots_dir = root / "evidence" / "plots"

    checks: List[Tuple[str, bool, str]] = []

    df_a = pd.read_csv(eng_root)
    df_b = pd.read_csv(eng_proc)
    expected_cols = list(ENGINEERED_FEATURES.keys())
    has_all = all(c in df_a.columns for c in expected_cols)
    num_df = df_a.select_dtypes(include="number")
    all_finite = bool(np.isfinite(num_df.values).all())
    csv_ok = (
        df_a.shape == (80, 13)
        and has_all
        and int(df_a.isna().sum().sum()) == 0
        and all_finite
        and df_a.equals(df_b)
    )
    checks.append(
        (
            "Test 1: Engineered CSV Schema, Zero Nulls & Parity",
            csv_ok,
            f"shape={df_a.shape}, added={len(expected_cols)}, finite={all_finite}, parity={df_a.equals(df_b)}",
        )
    )

    with open(summary_json, "r", encoding="utf-8") as f:
        rep = json.load(f)
    rep_ok = (
        rep.get("shape_before") == [80, 7]
        and rep.get("shape_after") == [80, 13]
        and set(rep.get("added_features", [])) == set(expected_cols)
        and "SMOTE" in rep.get("task_mismatch_note", "")
    )
    checks.append(
        (
            "Test 2: Feature Engineering Summary JSON Validity",
            rep_ok,
            f"before={rep.get('shape_before')} -> after={rep.get('shape_after')}, top_corr={list(rep.get('correlations_after', {}).items())[:2]}",
        )
    )

    for idx, pname in enumerate(EXPECTED_PLOTS, start=3):
        ok, msg = _verify_png(plots_dir / pname)
        checks.append((f"Test {idx}: Plot Verification ({pname})", ok, msg))

    if include_notebook:
        nb_path = root / "notebooks" / "feature_engineering.ipynb"
        try:
            import nbformat

            nb = nbformat.read(nb_path, as_version=4)
            mode = "saved outputs"
            if execute_notebook:
                from nbclient import NotebookClient

                nb_copy = nbformat.from_dict(nb)
                NotebookClient(nb_copy, timeout=90, kernel_name="python3", resources={"metadata": {"path": str(nb_path.parent)}}).execute()
                nb = nb_copy
                mode = "live nbclient execution"

            code_cells = [c for c in nb.cells if c.cell_type == "code"]
            exec_counts = [c.get("execution_count") for c in code_cells]
            errors = [o for c in code_cells for o in c.get("outputs", []) if o.get("output_type") == "error"]
            nb_ok = len(code_cells) > 0 and exec_counts == list(range(1, len(code_cells) + 1)) and len(errors) == 0
            checks.append(
                (
                    "Test 6: Executed Notebook Integrity",
                    nb_ok,
                    f"{len(nb.cells)} cells, {len(code_cells)} code cells, errors={len(errors)}, mode={mode}",
                )
            )
        except Exception as exc:
            checks.append(("Test 6: Executed Notebook Integrity", False, str(exc)))

    passed = sum(1 for _, ok, _ in checks if ok)
    failed = len(checks) - passed
    return passed, failed, checks


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="W2D3 Validation Suite")
    parser.add_argument("--execute-notebook", action="store_true", help="Re-execute notebook via nbclient.")
    args = parser.parse_args()

    print("=" * 72)
    print("RUNNING W2D3 AUTOMATED VALIDATION SUITE")
    print("=" * 72)
    passed, failed, checks = validate_w2d3_artifacts(
        include_notebook=True, execute_notebook=args.execute_notebook
    )
    for name, ok, msg in checks:
        print(f"[{'PASSED' if ok else 'FAILED'}] {name}: {msg}")
    print("-" * 72)
    print(f"Total: {passed + failed} | Passed: {passed} | Failed: {failed}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
