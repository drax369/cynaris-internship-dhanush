"""W2D2 — Automated Artifact & Integrity Validation Suite."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import List, Optional, Tuple
import pandas as pd

_PKG_ROOT = Path(__file__).resolve().parent.parent
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

EXPECTED_PLOTS = [
    "missingness_before_after.png",
    "imputation_distributions.png",
]


def _verify_png(path: Path) -> Tuple[bool, str]:
    if not path.is_file() or path.stat().st_size < 5000:
        return False, f"Missing or too small: {path}"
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


def validate_w2d2_artifacts(
    base_dir: Optional[Path] = None,
    include_notebook: bool = True,
    execute_notebook: bool = False,
) -> Tuple[int, int, List[Tuple[str, bool, str]]]:
    """Verify raw CSV, cleaned CSVs, JSON report, plots, and optional notebook."""
    root = Path(base_dir).resolve() if base_dir is not None else _PKG_ROOT
    raw_csv = root / "data" / "raw" / "sample_dataset.csv"
    clean_root_csv = root / "data" / "cleaned_dataset.csv"
    clean_proc_csv = root / "data" / "processed" / "cleaned_dataset.csv"
    report_json = root / "data" / "processed" / "cleaning_report.json"
    plots_dir = root / "evidence" / "plots"

    checks: List[Tuple[str, bool, str]] = []

    # 1. Raw dataset check
    raw_df = pd.read_csv(raw_csv)
    raw_ok = (
        raw_df.shape == (80, 8)
        and int(raw_df["study_hrs"].isna().sum()) == 8
        and int(raw_df["study_mode"].isna().sum()) == 5
        and int(raw_df["optional_notes"].isna().sum()) == 50
    )
    checks.append(
        (
            "Test 1: Raw Dataset Integrity",
            raw_ok,
            f"shape={raw_df.shape}, nulls={{study_hrs:{raw_df['study_hrs'].isna().sum()}, study_mode:{raw_df['study_mode'].isna().sum()}, optional_notes:{raw_df['optional_notes'].isna().sum()}}}",
        )
    )

    # 2. Cleaned CSVs parity and zero-missingness check
    df_a = pd.read_csv(clean_root_csv)
    df_b = pd.read_csv(clean_proc_csv)
    parity_ok = (
        df_a.shape == (80, 7)
        and int(df_a.isna().sum().sum()) == 0
        and "optional_notes" not in df_a.columns
        and df_a.equals(df_b)
    )
    checks.append(
        (
            "Test 2: Cleaned CSVs Zero Nulls & Parity",
            parity_ok,
            f"shape={df_a.shape}, total_nulls={int(df_a.isna().sum().sum())}, root_equals_processed={df_a.equals(df_b)}",
        )
    )

    # 3. Grade-to-score consistency check
    expected_grades = pd.cut(
        df_a["final_score"], bins=[0, 59, 74, 89, 100], labels=["F", "C", "B", "A"], include_lowest=True
    ).astype(str)
    grade_ok = bool((df_a["grade"].astype(str) == expected_grades).all())
    checks.append(("Test 3: Grade vs Final Score Consistency", grade_ok, "All 80 grade labels match final_score bins"))

    # 4. JSON cleaning report check
    with open(report_json, "r", encoding="utf-8") as f:
        rep = json.load(f)
    rep_ok = (
        rep.get("dropped_columns") == ["optional_notes"]
        and rep.get("numeric_fill_values", {}).get("study_hrs") == 4.55
        and rep.get("categorical_fill_values", {}).get("study_mode") == "Group_Study"
        and rep.get("remaining_missing_values") == 0
    )
    checks.append(("Test 4: Cleaning Report JSON Accuracy", rep_ok, f"dropped={rep.get('dropped_columns')}, numeric={rep.get('numeric_fill_values')}, cat={rep.get('categorical_fill_values')}"))

    # 5. Visualization checks
    for idx, pname in enumerate(EXPECTED_PLOTS, start=5):
        ok, msg = _verify_png(plots_dir / pname)
        checks.append((f"Test {idx}: Plot Verification ({pname})", ok, msg))

    # 6. Notebook check
    if include_notebook:
        nb_path = root / "notebooks" / "missing_data_handling.ipynb"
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
                    "Test 7: Executed Notebook Integrity",
                    nb_ok,
                    f"{len(nb.cells)} cells, {len(code_cells)} code cells, errors={len(errors)}, mode={mode}",
                )
            )
        except Exception as exc:
            checks.append(("Test 7: Executed Notebook Integrity", False, str(exc)))

    passed = sum(1 for _, ok, _ in checks if ok)
    failed = len(checks) - passed
    return passed, failed, checks


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="W2D2 Validation Suite")
    parser.add_argument("--execute-notebook", action="store_true", help="Re-execute notebook via nbclient.")
    args = parser.parse_args()

    print("=" * 72)
    print("RUNNING W2D2 AUTOMATED VALIDATION SUITE")
    print("=" * 72)
    passed, failed, checks = validate_w2d2_artifacts(
        include_notebook=True, execute_notebook=args.execute_notebook
    )
    for name, ok, msg in checks:
        print(f"[{'PASSED' if ok else 'FAILED'}] {name}: {msg}")
    print("-" * 72)
    print(f"Total: {passed + failed} | Passed: {passed} | Failed: {failed}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
