"""W3D1 orchestrator: Diabetes regression exercise + Titanic LogisticRegression baseline."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from src.linear_regression_exercise import run_regression_learning_exercise
from src.project_baseline import run_titanic_baseline


def default_base_dir() -> Path:
    """Resolve the W3D1 activity root."""
    return Path(__file__).resolve().parent.parent


def run_w3d1(base_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Run both W3D1 workflows and persist a consolidated summary JSON."""
    root = Path(base_dir) if base_dir is not None else default_base_dir()
    processed_dir = root / "data" / "processed"
    plots_dir = root / "evidence" / "plots"
    processed_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    reg_summary = run_regression_learning_exercise(plots_dir=plots_dir, processed_dir=processed_dir, random_state=42)
    clf_summary = run_titanic_baseline(base_dir=root, random_state=42, test_size=0.2)

    combined = {
        "learning_exercise_regression": reg_summary,
        "project_task_baseline": clf_summary,
    }
    summary_path = processed_dir / "w3d1_summary.json"
    summary_path.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    return combined


def main() -> int:
    """CLI entry point for W3D1."""
    summary = run_w3d1()
    reg = summary["learning_exercise_regression"]
    clf = summary["project_task_baseline"]

    print("=== W3D1 Learning Exercise: LinearRegression / Ridge / Lasso (Diabetes) ===")
    print(f"Intercept: {reg['linear_regression']['intercept']} | Coefficients: {reg['linear_regression']['standardized_coefficients']}")
    for row in reg["comparison"]:
        print(f"  {row['model']}: MSE={row['mse']} | RMSE={row['rmse']} | MAE={row['mae']} | R2={row['r2']}")

    print("\n=== W3D1 Project Baseline: Titanic LogisticRegression (via W2D5 pipeline) ===")
    print(f"Train shape={clf['train_shape']} | Test shape={clf['test_shape']}")
    print(f"Holdout metrics: {clf['metrics']}")
    print("Five sample predictions vs actual:")
    for item in clf["sample_predictions_5"]:
        print(f"  row={item['row_index']} actual={item['actual_survived']} pred={item['predicted_survived']} prob={item['predicted_prob_survived']}")
    print(f"Saved: {clf['linear_predictions_csv']} | {clf['results_csv']}")
    return 0


if __name__ == "__main__":
    if __package__ is None or __package__ == "":
        sys.path.insert(0, str(default_base_dir()))
    raise SystemExit(main())
