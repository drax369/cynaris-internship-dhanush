"""W3D2 orchestrator: Classification learning exercise + Titanic RandomForest project task."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from src.classification_exercise import run_classification_learning_exercise
from src.ensemble_classification import run_random_forest_project


def default_base_dir() -> Path:
    """Resolve W3D2 activity root."""
    return Path(__file__).resolve().parent.parent


def run_w3d2(base_dir: Optional[Path] = None, w3d1_results_path: Optional[Path] = None) -> Dict[str, Any]:
    """Execute W3D2 learning exercise and RandomForest project comparison."""
    root = Path(base_dir) if base_dir is not None else default_base_dir()
    processed_dir = root / "data" / "processed"
    plots_dir = root / "evidence" / "plots"
    processed_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    ex = run_classification_learning_exercise(plots_dir=plots_dir, random_state=42)
    proj = run_random_forest_project(base_dir=root, w3d1_results_path=w3d1_results_path, random_state=42, test_size=0.2)

    combined = {"learning_exercise": ex, "project_task": proj}
    (processed_dir / "w3d2_summary.json").write_text(json.dumps(combined, indent=2), encoding="utf-8")
    return combined


def main() -> int:
    """CLI entry point for W3D2."""
    summary = run_w3d2()
    ex = summary["learning_exercise"]
    proj = summary["project_task"]
    print("=== W3D2 Learning Exercise: Binary (Breast Cancer) & Multiclass (Iris) LogisticRegression ===")
    print("Breast Cancer:", ex["binary_breast_cancer"])
    print("Iris Multiclass:", ex["multiclass_iris"])
    print("\n=== W3D2 Project Task: Titanic RandomForestClassifier vs W3D1 Baseline ===")
    print("RandomForest Metrics:", proj["metrics"])
    print("Baseline Comparison:", proj["baseline_comparison"])
    print("Top 5 Feature Importances:")
    for item in proj["top5_feature_importances"]:
        print(f"  {item['feature']}: {item['importance']:.4f}")
    return 0


if __name__ == "__main__":
    if __package__ is None or __package__ == "":
        sys.path.insert(0, str(default_base_dir()))
    raise SystemExit(main())
