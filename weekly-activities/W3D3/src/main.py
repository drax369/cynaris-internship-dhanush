"""W3D3 orchestrator: Decision Tree theory/overfitting exercise + Titanic DecisionTree(max_depth=5)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from src.decision_tree_project import run_decision_tree_project
from src.trees_exercise import run_trees_learning_exercise


def default_base_dir() -> Path:
    """Resolve W3D3 activity root."""
    return Path(__file__).resolve().parent.parent


def run_w3d3(base_dir: Optional[Path] = None, w3d2_results_path: Optional[Path] = None) -> Dict[str, Any]:
    """Run W3D3 learning exercise and DecisionTreeClassifier(max_depth=5) project task."""
    root = Path(base_dir) if base_dir is not None else default_base_dir()
    processed_dir = root / "data" / "processed"
    plots_dir = root / "evidence" / "plots"
    processed_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    ex = run_trees_learning_exercise(plots_dir=plots_dir, random_state=42)
    proj = run_decision_tree_project(base_dir=root, w3d2_results_path=w3d2_results_path, random_state=42, test_size=0.2)
    combined = {"learning_exercise": ex, "project_task": proj}
    (processed_dir / "w3d3_summary.json").write_text(json.dumps(combined, indent=2), encoding="utf-8")
    return combined


def main() -> int:
    """CLI entry point for W3D3."""
    summary = run_w3d3()
    ex = summary["learning_exercise"]
    proj = summary["project_task"]
    print("=== W3D3 Learning Exercise: Gini, Information Gain & Depth Overfitting ===")
    print("Analytical split:", ex["analytical_split_example"])
    print("Depth sweep summary:", {k: ex["depth_sweep"][k] for k in ("best_test_depth", "best_test_accuracy", "unpruned_max_depth_train_acc", "unpruned_max_depth_test_acc")})
    print("\n=== W3D3 Project Task: DecisionTreeClassifier(max_depth=5) on Titanic ===")
    print(f"Tree depth={proj['tree_depth']} | leaves={proj['n_leaves']} | metrics={proj['metrics']}")
    print("Top 5 importances:", proj["top5_feature_importances"])
    return 0


if __name__ == "__main__":
    if __package__ is None or __package__ == "":
        sys.path.insert(0, str(default_base_dir()))
    raise SystemExit(main())
