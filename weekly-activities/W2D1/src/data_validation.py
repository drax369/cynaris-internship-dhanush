"""W2D1 — Schema Validation and End-to-End Artifact Verification Suite.

Provides reusable runtime schema validators for pipeline ingestion plus a
standalone automated verification suite covering dataset invariants,
processed CSV/JSON artifacts, Pillow image integrity, and notebook checks.
"""

import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

# Allow running both via `python -m src.data_validation` and direct script path
_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR.parent) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR.parent))

from src.data_loader import (
    DATASET_ROWS,
    EXPECTED_STUDY_HRS_MISSING,
    GRADE_LABEL_COLUMN,
    RAW_COLUMNS,
    TARGET_COLUMN,
    VALID_GRADES,
    load_or_generate_raw_dataset,
)

EXPECTED_PLOT_FILES: List[str] = [
    "original_distributions.png",
    "standard_scaler_distributions.png",
    "minmax_scaler_distributions.png",
    "robust_scaler_distributions.png",
    "scaling_comparison.png",
    "feature_selection_scores.png",
    "selected_features.png",
]


def validate_raw_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """Validate structural invariants and domain bounds of the raw dataset.

    Parameters
    ----------
    df : pd.DataFrame
        Raw student performance DataFrame.

    Returns
    -------
    Dict[str, Any]
        Structured validation report confirming passed checks.

    Raises
    ------
    ValueError
        If any schema, missing-value, range, or grade-label invariant fails.
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError("Input dataset must be a pandas DataFrame.")

    if df.shape != (DATASET_ROWS, len(RAW_COLUMNS)):
        raise ValueError(
            f"Expected shape ({DATASET_ROWS}, {len(RAW_COLUMNS)}), got {df.shape}."
        )

    if list(df.columns) != RAW_COLUMNS:
        raise ValueError(
            f"Column mismatch: expected {RAW_COLUMNS}, got {list(df.columns)}."
        )

    numeric_cols = ["age", "study_hrs", "assignments", "midterm", "final_score"]
    for col in numeric_cols:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(f"Column '{col}' must be numeric, got {df[col].dtype}.")

    null_counts = df.isnull().sum().to_dict()
    if int(null_counts["study_hrs"]) != EXPECTED_STUDY_HRS_MISSING:
        raise ValueError(
            f"Expected {EXPECTED_STUDY_HRS_MISSING} missing values in 'study_hrs', "
            f"got {null_counts['study_hrs']}."
        )

    non_study_cols = [c for c in RAW_COLUMNS if c != "study_hrs"]
    unexpected_nulls = {c: int(null_counts[c]) for c in non_study_cols if null_counts[c] > 0}
    if unexpected_nulls:
        raise ValueError(
            f"Unexpected missing values in columns expected to be complete: {unexpected_nulls}"
        )

    grade_values = set(df[GRADE_LABEL_COLUMN].astype(str).unique())
    invalid_grades = grade_values - set(VALID_GRADES)
    if invalid_grades:
        raise ValueError(f"Invalid grade labels detected: {sorted(invalid_grades)}")

    if (df[TARGET_COLUMN] < 0).any() or (df[TARGET_COLUMN] > 100).any():
        raise ValueError("final_score contains out-of-range values outside [0, 100].")

    if (df["age"] < 19).any() or (df["age"] > 27).any():
        raise ValueError("age contains values outside expected generator range [19, 27].")

    if (df["assignments"] < 0).any() or (df["assignments"] > 9).any():
        raise ValueError("assignments contains values outside expected range [0, 9].")

    if (df["midterm"] < 0).any() or (df["midterm"] > 100).any():
        raise ValueError("midterm contains values outside expected range [0, 100].")

    non_null_study = df["study_hrs"].dropna()
    if not np.isfinite(non_null_study).all() or (non_null_study <= 0).any():
        raise ValueError("study_hrs must be strictly > 0 and finite wherever present.")

    expected_grades = pd.cut(
        df[TARGET_COLUMN],
        bins=[0, 59, 74, 89, 100],
        labels=VALID_GRADES,
        include_lowest=True,
    ).astype(str)
    mismatch_mask = df[GRADE_LABEL_COLUMN].astype(str) != expected_grades
    if mismatch_mask.any():
        bad_indices = df.index[mismatch_mask].tolist()[:5]
        raise ValueError(
            f"Inconsistent grade labels relative to final_score bins at row indices {bad_indices}."
        )

    return {
        "valid": True,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "study_hrs_missing": int(null_counts["study_hrs"]),
        "unexpected_missing": 0,
        "grade_labels_verified": sorted(grade_values),
        "grade_score_consistency_verified": True,
    }


def verify_plot_image(plot_path: Path, min_file_size: int = 5000) -> Tuple[bool, str]:
    """Verify plot PNG using Pillow for non-zero dimensions and non-blank pixels."""
    if not plot_path.is_file():
        return False, f"File not found: {plot_path}"

    file_size = plot_path.stat().st_size
    if file_size < min_file_size:
        return False, f"File size {file_size} bytes below minimum {min_file_size}."

    try:
        from PIL import Image

        with Image.open(plot_path) as img:
            w, h = img.size
            if w <= 0 or h <= 0:
                return False, f"Invalid dimensions {w}x{h}."
            extrema = img.getextrema()
            if isinstance(extrema, list) or (
                isinstance(extrema, tuple) and isinstance(extrema[0], tuple)
            ):
                has_variation = any(ch_min < ch_max for ch_min, ch_max in extrema[:3])
            else:
                has_variation = extrema[0] < extrema[1]
            if not has_variation:
                return False, f"Blank image (zero pixel variance): {plot_path.name}"
            return True, f"{plot_path.name} ({w}x{h}, {file_size:,} bytes, pixel variance confirmed)"
    except Exception as exc:
        return False, f"Pillow verification failed: {exc}"


def validate_pipeline_artifacts(base_dir: Optional[Path] = None) -> Tuple[int, int, List[Tuple[str, bool, str]]]:
    """Verify all generated CSV, JSON, and PNG artifacts in W2D1."""
    if base_dir is None:
        base_dir = Path(__file__).resolve().parent.parent

    raw_csv = base_dir / "data" / "raw" / "student_performance.csv"
    processed_dir = base_dir / "data" / "processed"
    processed_csv = processed_dir / "student_performance_processed.csv"
    plots_dir = base_dir / "evidence" / "plots"

    results: List[Tuple[str, bool, str]] = []

    def record(name: str, passed: bool, detail: str) -> None:
        results.append((name, passed, detail))

    # 1. Raw dataset checks
    try:
        if not raw_csv.is_file() or raw_csv.stat().st_size == 0:
            record("Test 1.1: Raw CSV Exists & Non-Empty", False, f"Missing/empty: {raw_csv}")
            raw_df = None
        else:
            record("Test 1.1: Raw CSV Exists & Non-Empty", True, f"Exists ({raw_csv.stat().st_size:,} bytes)")
            raw_df, _ = load_or_generate_raw_dataset(csv_path=raw_csv, force_regenerate=False)
    except Exception as exc:
        record("Test 1.1: Raw CSV Exists & Non-Empty", False, str(exc))
        raw_df = None

    try:
        if raw_df is not None:
            raw_audit = validate_raw_dataset(raw_df)
            record(
                "Test 1.2: Raw Schema, 8 Missing Study Hours & Valid Grades",
                True,
                f"Shape=({raw_audit['rows']}, {raw_audit['columns']}), study_hrs nulls={raw_audit['study_hrs_missing']}, grades={raw_audit['grade_labels_verified']}",
            )
        else:
            record("Test 1.2: Raw Schema, 8 Missing Study Hours & Valid Grades", False, "Raw DataFrame unavailable")
    except Exception as exc:
        record("Test 1.2: Raw Schema, 8 Missing Study Hours & Valid Grades", False, str(exc))

    # 2. Processed CSV checks
    try:
        if not processed_csv.is_file():
            record("Test 2.1: Processed CSV Complete & Zero Residual Predictor Nulls", False, f"Missing: {processed_csv}")
        else:
            proc_df = pd.read_csv(processed_csv)
            has_split = "split" in proc_df.columns and set(proc_df["split"].unique()) == {"train", "test"}
            has_rows = len(proc_df) == DATASET_ROWS
            imputed_zero_nulls = int(proc_df["study_hrs"].isnull().sum()) == 0
            train_cnt = int((proc_df["split"] == "train").sum()) if "split" in proc_df.columns else 0
            test_cnt = int((proc_df["split"] == "test").sum()) if "split" in proc_df.columns else 0
            passed = has_split and has_rows and imputed_zero_nulls
            record(
                "Test 2.1: Processed CSV Complete & Zero Residual Predictor Nulls",
                passed,
                f"Rows={len(proc_df)}, Cols={proc_df.shape[1]}, train={train_cnt}, test={test_cnt}, study_hrs nulls={proc_df['study_hrs'].isnull().sum()}",
            )
    except Exception as exc:
        record("Test 2.1: Processed CSV Complete & Zero Residual Predictor Nulls", False, str(exc))

    # 3. JSON summaries checks
    json_targets = {
        "encoding_summary.json": ["label_encoder", "onehot_encoder", "ordinal_encoder", "comparison_notes"],
        "scaling_summary.json": ["leakage_guard", "train_before_stats", "scalers"],
        "feature_selection_summary.json": [
            "k_requested",
            "selected_features",
            "candidate_feature_scores",
            "leakage_audit",
            "selected_feature_correlation_matrix",
            "max_abs_off_diagonal_correlation",
        ],
        "pipeline_summary.json": ["dataset_profile", "split_summary", "imputation_summary", "encoding_summary_path", "scaling_summary_path", "feature_selection_summary_path"],
    }
    for fname, req_keys in json_targets.items():
        fpath = processed_dir / fname
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
            missing_keys = [k for k in req_keys if k not in data]
            extra_ok = True
            detail = f"Valid JSON with {len(data)} root keys"
            if fname == "feature_selection_summary.json" and not missing_keys:
                sel = data["selected_features"]
                audit = data["leakage_audit"]
                extra_ok = (
                    len(sel) == 5
                    and not audit.get("final_score_in_candidates", True)
                    and not audit.get("grade_in_candidates", True)
                )
                detail = f"5 selected features: {sel}; target leakage prevented={extra_ok}"
            record(
                f"Test 2.2 ({fname}): Schema & Content Validity",
                (len(missing_keys) == 0) and extra_ok,
                detail if not missing_keys else f"Missing keys: {missing_keys}",
            )
        except Exception as exc:
            record(f"Test 2.2 ({fname}): Schema & Content Validity", False, str(exc))

    # 4. Visualization Pillow checks
    for idx, plot_name in enumerate(EXPECTED_PLOT_FILES, start=1):
        ok, detail = verify_plot_image(plots_dir / plot_name)
        record(f"Test 3.{idx}: Plot Verification ({plot_name})", ok, detail)

    passed_count = sum(1 for _, p, _ in results if p)
    failed_count = len(results) - passed_count
    return passed_count, failed_count, results


def run_all_validations(
    include_notebook_check: bool = True,
    execute_notebook: bool = False,
) -> int:
    """Run complete artifact, plot, and notebook validation checks."""
    base_dir = Path(__file__).resolve().parent.parent
    print("=" * 80)
    print("RUNNING W2D1 COMPREHENSIVE VALIDATION SUITE")
    print("=" * 80)

    passed_count, failed_count, results = validate_pipeline_artifacts(base_dir=base_dir)

    if include_notebook_check:
        nb_path = base_dir / "notebooks" / "feature_engineering_encoding.ipynb"
        try:
            import nbformat

            with open(nb_path, "r", encoding="utf-8") as f:
                nb = nbformat.read(f, as_version=4)

            nb_mode = "saved outputs inspection"
            if execute_notebook:
                from nbclient import NotebookClient

                nb_copy = nbformat.from_dict(nb)
                client = NotebookClient(
                    nb_copy,
                    timeout=90,
                    kernel_name="python3",
                    resources={"metadata": {"path": str(nb_path.parent)}},
                )
                client.execute()
                nb = nb_copy
                nb_mode = "live nbclient execution"

            code_cells = [c for c in nb.cells if c.cell_type == "code"]
            exec_counts = [c.get("execution_count") for c in code_cells]
            errors = [
                out
                for c in code_cells
                for out in c.get("outputs", [])
                if out.get("output_type") == "error"
            ]
            has_outputs = all(len(c.get("outputs", [])) > 0 for c in code_cells)
            ok = (
                len(code_cells) > 0
                and all(ec is not None for ec in exec_counts)
                and exec_counts == list(range(1, len(code_cells) + 1))
                and has_outputs
                and len(errors) == 0
            )
            detail = (
                f"{len(nb.cells)} total cells, {len(code_cells)} code cells, "
                f"sequential counts={exec_counts == list(range(1, len(code_cells) + 1))}, "
                f"errors={len(errors)}, mode={nb_mode}"
            )
            results.append(("Test 4.1: Executed Notebook Integrity", ok, detail))
            if ok:
                passed_count += 1
            else:
                failed_count += 1
        except Exception as exc:
            results.append(("Test 4.1: Executed Notebook Integrity", False, str(exc)))
            failed_count += 1

    for name, passed, detail in results:
        status = "[PASSED]" if passed else "[FAILED]"
        print(f"{status} {name}")
        print(f"       Details: {detail}")

    total = passed_count + failed_count
    print("\n" + "=" * 80)
    print("VALIDATION SUMMARY")
    print("=" * 80)
    print(f"Total Checks Executed : {total}")
    print(f"Checks Passed         : {passed_count}")
    print(f"Checks Failed         : {failed_count}")
    if failed_count == 0:
        print("\n>>> ALL W2D1 VALIDATION CHECKS PASSED SUCCESSFULLY! <<<")
        return 0
    print("\n>>> W2D1 VALIDATION FAILED! <<<")
    return 1


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="W2D1 Automated Validation Suite")
    parser.add_argument(
        "--execute-notebook",
        action="store_true",
        help="Re-execute feature_engineering_encoding.ipynb via nbclient instead of checking saved outputs only.",
    )
    args = parser.parse_args()
    sys.exit(run_all_validations(execute_notebook=args.execute_notebook))
