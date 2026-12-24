"""W2D4 — Normalisation, Scaling & Leakage-Safe Cross-Validation Orchestrator."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Optional

_PKG_ROOT = Path(__file__).resolve().parent.parent
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from src.data_loader import NUMERIC_SCALING_FEATURES, load_engineered_dataset
from src.data_validation import validate_w2d4_artifacts
from src.scaling_pipeline import run_scaling_and_cv_workflow
from src.visualizations import generate_all_visualizations


def run_pipeline(
    base_dir: Optional[Path] = None,
    source_path: Optional[Path] = None,
) -> int:
    """Execute end-to-end W2D4 scaling, leakage contrast, 5-fold CV, and model export."""
    root = Path(base_dir).resolve() if base_dir is not None else _PKG_ROOT
    print("=" * 72)
    print("W2D4 — NORMALISATION, SCALING & CROSS-VALIDATION PIPELINE")
    print("=" * 72)

    df = load_engineered_dataset(base_dir=root, source_path=source_path)
    print(f"\nLoaded engineered dataset: {df.shape[0]} rows x {df.shape[1]} columns")

    models_dir = root / "models"
    report_path = root / "data" / "processed" / "scaling_report.json"
    res = run_scaling_and_cv_workflow(
        df,
        models_dir=models_dir,
        report_path=report_path,
        test_size=0.2,
        random_state=42,
    )
    summary = res["summary"]

    print(f"Split before scaling : train={summary['split']['train_rows']}, test={summary['split']['test_rows']}")
    print(f"Target scaled        : {summary['target_scaled']} (excluded: {summary['excluded_leakage_columns']})")
    print("\n5-Fold Leakage-Safe CV & Holdout Evaluation (Ridge alpha=1.0):")
    for key, metrics in summary["cross_validation_and_holdout"].items():
        print(
            f"  * {metrics['scaler']:14}: CV RMSE={metrics['cv_rmse_mean']:.4f} +/- {metrics['cv_rmse_std']:.4f}, "
            f"CV R2={metrics['cv_r2_mean']:.4f} | Holdout RMSE={metrics['holdout_test_rmse']:.4f}, R2={metrics['holdout_test_r2']:.4f}"
        )

    viz = generate_all_visualizations(
        res["X_train_num"],
        res["scaled_train"],
        summary["cross_validation_and_holdout"],
        NUMERIC_SCALING_FEATURES,
        root / "docs",
        root / "evidence" / "plots",
    )
    print(f"\nVisualizations generated: {viz}")

    passed, failed, checks = validate_w2d4_artifacts(base_dir=root, include_notebook=False)
    print(f"\nArtifact checks: {passed}/{passed + failed} passed (failed={failed})")
    for name, ok, msg in checks:
        print(f"  [{'PASSED' if ok else 'FAILED'}] {name}: {msg}")

    return 0 if failed == 0 else 1


def main() -> None:
    sys.exit(run_pipeline())


if __name__ == "__main__":
    main()
