"""W3D4 orchestrator: SVM/KNN/Bagging exercise + Titanic final model selection & packaging."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from src.model_selection_final import run_final_model_selection
from src.svm_knn_exercise import run_svm_knn_learning_exercise


def default_base_dir() -> Path:
    """Resolve W3D4 activity root."""
    return Path(__file__).resolve().parent.parent


def run_w3d4(base_dir: Optional[Path] = None, w3d3_results_path: Optional[Path] = None) -> Dict[str, Any]:
    """Run W3D4 SVM/KNN learning exercise and final Titanic model selection."""
    root = Path(base_dir) if base_dir is not None else default_base_dir()
    processed_dir = root / "data" / "processed"
    plots_dir = root / "evidence" / "plots"
    processed_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    ex = run_svm_knn_learning_exercise(plots_dir=plots_dir, random_state=42)
    proj = run_final_model_selection(base_dir=root, w3d3_results_path=w3d3_results_path, random_state=42, test_size=0.2)
    combined = {"learning_exercise": ex, "project_task": proj}
    (processed_dir / "w3d4_summary.json").write_text(json.dumps(combined, indent=2), encoding="utf-8")
    return combined


def main() -> int:
    """CLI entry point for W3D4."""
    summary = run_w3d4()
    ex = summary["learning_exercise"]
    proj = summary["project_task"]
    print("=== W3D4 Learning Exercise: SVM, KNN Scaling Impact & RandomForest Bagging ===")
    print("Scaling impact:", ex["scaling_impact"])
    print("Bagging vs RF:", ex["bagging_vs_rf"])
    print("\n=== W3D4 Project Task: Final Model Selection & Joblib Pipeline ===")
    print("Selected best model (by compatible ROC-AUC):", proj["selected_best_model"])
    print(f"Verified holdout ROC-AUC={proj['verified_holdout_roc_auc']} | Accuracy={proj['verified_holdout_accuracy']}")
    print("Saved:", proj["best_model_pkl"], "|", proj["model_card_md"])
    return 0


if __name__ == "__main__":
    if __package__ is None or __package__ == "":
        sys.path.insert(0, str(default_base_dir()))
    raise SystemExit(main())
