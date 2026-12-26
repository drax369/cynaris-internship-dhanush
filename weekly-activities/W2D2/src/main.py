"""W2D2 entry point for missing-data handling."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Optional
import pandas as pd

_PKG_ROOT = Path(__file__).resolve().parent.parent
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from src.data_validation import validate_w2d2_artifacts
from src.missing_data import clean_missing_data
from src.visualizations import generate_all_visualizations


def run_pipeline(base_dir: Optional[Path] = None) -> int:
    """Load, clean, visualize, validate, and export the W2D2 sample dataset."""
    root = Path(base_dir).resolve() if base_dir is not None else _PKG_ROOT
    raw_path = root / "data" / "raw" / "sample_dataset.csv"
    if not raw_path.is_file():
        fallback = root / "data" / "sample_dataset.csv"
        if fallback.is_file():
            raw_path = fallback
        else:
            print(f"CRITICAL ERROR: Dataset not found at {raw_path}")
            return 1

    processed_dir = root / "data" / "processed"
    cleaned_root_path = root / "data" / "cleaned_dataset.csv"
    cleaned_processed_path = processed_dir / "cleaned_dataset.csv"
    report_path = processed_dir / "cleaning_report.json"
    plots_dir = root / "evidence" / "plots"

    print("=" * 72)
    print("W2D2 — MISSING DATA HANDLING PIPELINE")
    print("=" * 72)

    df = pd.read_csv(raw_path)
    print(f"\nLoaded dataset: {df.shape[0]} rows x {df.shape[1]} columns")
    print("\nMissing values before cleaning:")
    print(df.isna().sum().to_string())

    cleaned, report = clean_missing_data(df, drop_threshold=0.40)

    processed_dir.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(cleaned_root_path, index=False)
    cleaned.to_csv(cleaned_processed_path, index=False)
    report_path.write_text(json.dumps(report, indent=4), encoding="utf-8")

    viz_manifest = generate_all_visualizations(df, cleaned, report, plots_dir)

    print("\nCleaning summary:")
    print(f"  Dropped columns        : {report['dropped_columns']}")
    print(f"  Numeric imputations    : {report['numeric_fill_values']}")
    print(f"  Categorical imputations: {report['categorical_fill_values']}")
    print(f"  Final shape            : {cleaned.shape}")
    print(f"  Remaining missing      : {int(cleaned.isna().sum().sum())}")
    print(f"  Plots generated        : {viz_manifest}")
    print(f"\nCleaned dataset (root)     : {cleaned_root_path}")
    print(f"Cleaned dataset (processed): {cleaned_processed_path}")
    print(f"Audit report               : {report_path}")

    passed, failed, checks = validate_w2d2_artifacts(base_dir=root, include_notebook=False)
    print(f"\nArtifact checks: {passed}/{passed + failed} passed (failed={failed})")
    for name, ok, detail in checks:
        print(f"  [{'PASSED' if ok else 'FAILED'}] {name}: {detail}")

    if failed != 0:
        print("\nW2D2 cleaning pipeline finished WITH FAILURES.")
        return 1

    print("\nW2D2 cleaning completed successfully.")
    return 0


def main() -> None:
    """CLI wrapper exiting with pipeline return code."""
    sys.exit(run_pipeline())


if __name__ == "__main__":
    main()
