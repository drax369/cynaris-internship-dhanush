"""W2D3 — Feature Engineering End-to-End Pipeline Orchestrator."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Optional

_PKG_ROOT = Path(__file__).resolve().parent.parent
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from src.data_loader import load_cleaned_student_dataset
from src.data_validation import validate_w2d3_artifacts
from src.eda_comparison import perform_eda_comparison
from src.feature_engineering import engineer_student_features
from src.visualizations import generate_all_visualizations


def run_pipeline(
    base_dir: Optional[Path] = None,
    source_path: Optional[Path] = None,
) -> int:
    """Ingest W2D2 cleaned data, engineer features, rerun EDA, plot, and validate."""
    root = Path(base_dir).resolve() if base_dir is not None else _PKG_ROOT
    print("=" * 72)
    print("W2D3 — FEATURE ENGINEERING PIPELINE")
    print("=" * 72)

    try:
        before_df = load_cleaned_student_dataset(base_dir=root, source_path=source_path)
    except Exception as exc:
        print(f"CRITICAL ERROR loading cleaned dataset: {exc}")
        return 1

    print(f"\nLoaded W2D2 cleaned dataset: {before_df.shape[0]} rows x {before_df.shape[1]} columns")

    after_df = engineer_student_features(before_df)
    print(f"Engineered dataset shape   : {after_df.shape[0]} rows x {after_df.shape[1]} columns")

    processed_dir = root / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    root_csv = root / "data" / "engineered_dataset.csv"
    proc_csv = processed_dir / "engineered_dataset.csv"
    summary_json = processed_dir / "feature_engineering_summary.json"

    after_df.to_csv(root_csv, index=False)
    after_df.to_csv(proc_csv, index=False)

    eda_summary = perform_eda_comparison(before_df, after_df, export_path=summary_json)
    print("\nTop Pearson correlations with final_score:")
    for feat, corr in list(eda_summary["correlations_after"].items())[:6]:
        print(f"  * {feat:28}: r = {corr:+.4f}")

    viz_manifest = generate_all_visualizations(
        before_df, after_df, eda_summary, root / "evidence" / "plots"
    )
    print(f"\nGenerated plots: {viz_manifest}")

    passed, failed, checks = validate_w2d3_artifacts(base_dir=root, include_notebook=False)
    print(f"\nArtifact checks: {passed}/{passed + failed} passed (failed={failed})")
    for name, ok, msg in checks:
        print(f"  [{'PASSED' if ok else 'FAILED'}] {name}: {msg}")

    return 0 if failed == 0 else 1


def main() -> None:
    sys.exit(run_pipeline())


if __name__ == "__main__":
    main()
