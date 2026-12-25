"""W3D5 orchestrator: GridSearchCV / RandomizedSearchCV + Week 4 RAG Enhancement Plan."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from src.enhancement_plan_builder import build_enhancement_plan
from src.tuning_exercise import run_hyperparameter_tuning


def default_base_dir() -> Path:
    """Resolve W3D5 activity root."""
    return Path(__file__).resolve().parent.parent


def run_w3d5(base_dir: Optional[Path] = None, w3d4_results_path: Optional[Path] = None) -> Dict[str, Any]:
    """Execute W3D5 hyperparameter tuning comparisons and generate docs/enhancement_plan.md."""
    root = Path(base_dir) if base_dir is not None else default_base_dir()
    processed_dir = root / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    tuning = run_hyperparameter_tuning(base_dir=root, w3d4_results_path=w3d4_results_path, random_state=42)
    plan = build_enhancement_plan(base_dir=root, results_csv_path=Path(tuning["results_csv"]))

    combined = {"hyperparameter_tuning": tuning, "enhancement_plan": plan}
    (processed_dir / "w3d5_summary.json").write_text(json.dumps(combined, indent=2), encoding="utf-8")
    return combined


def main() -> int:
    """CLI entry point for W3D5."""
    summary = run_w3d5()
    bc = summary["hyperparameter_tuning"]["breast_cancer_tuning"]
    ti = summary["hyperparameter_tuning"]["titanic_tuning"]
    plan = summary["enhancement_plan"]

    print("=== W3D5 Learning Exercise: GridSearchCV & RandomizedSearchCV (Breast Cancer) ===")
    print(bc)
    print("\n=== W3D5 Titanic Train-Only CV Tuning ===")
    print(ti)
    print("\n=== W3D5 Enhancement Plan Generated ===")
    print(plan)
    return 0


if __name__ == "__main__":
    if __package__ is None or __package__ == "":
        sys.path.insert(0, str(default_base_dir()))
    raise SystemExit(main())
