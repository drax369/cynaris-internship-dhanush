"""W2D4 — Automated Artifact, Model Persistence, and Notebook Validation Suite."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import List, Optional, Tuple
import joblib
import numpy as np
import pandas as pd

_PKG_ROOT = Path(__file__).resolve().parent.parent
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from src.data_loader import ALL_PREDICTOR_FEATURES, NUMERIC_SCALING_FEATURES


def _verify_png(path: Path) -> Tuple[bool, str]:
    if not path.is_file() or path.stat().st_size < 5000:
        return False, f"Missing or undersized PNG: {path}"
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
            return False, f"Blank or zero-dim PNG: {path.name}"
        return True, f"{path.name} ({w}x{h}, {path.stat().st_size:,} bytes)"


def validate_w2d4_artifacts(
    base_dir: Optional[Path] = None,
    include_notebook: bool = True,
    execute_notebook: bool = False,
) -> Tuple[int, int, List[Tuple[str, bool, str]]]:
    """Verify models/scaler.pkl, preprocessing_pipeline.pkl, report JSON, plots, and notebook."""
    root = Path(base_dir).resolve() if base_dir is not None else _PKG_ROOT
    scaler_pkl = root / "models" / "scaler.pkl"
    pipe_pkl = root / "models" / "preprocessing_pipeline.pkl"
    report_json = root / "data" / "processed" / "scaling_report.json"
    docs_png = root / "docs" / "scaling_comparison.png"
    plots_dir = root / "evidence" / "plots"

    checks: List[Tuple[str, bool, str]] = []

    # 1. JSON report & leakage check
    with open(report_json, "r", encoding="utf-8") as f:
        rep = json.load(f)
    rep_ok = (
        rep.get("target_scaled") is False
        and rep.get("expected_scaler_input_features") == NUMERIC_SCALING_FEATURES
        and rep.get("split", {}).get("train_rows") == 64
        and rep.get("split", {}).get("test_rows") == 16
        and set(["standard", "minmax", "robust"]).issubset(rep.get("cross_validation_and_holdout", {}).keys())
    )
    checks.append(("Test 1: Scaling Report JSON & Leakage Audit", rep_ok, f"train=64, test=16, target_scaled={rep.get('target_scaled')}"))

    # 2. scaler.pkl reload & transform verification
    raw_df = pd.read_csv(root / "data" / "raw" / "engineered_dataset.csv")
    scaler_obj = joblib.load(scaler_pkl)
    scaled_sample = scaler_obj.transform(raw_df[NUMERIC_SCALING_FEATURES].iloc[:5])
    scaler_ok = (
        scaled_sample.shape == (5, len(NUMERIC_SCALING_FEATURES))
        and bool(np.isfinite(scaled_sample).all())
        and list(getattr(scaler_obj, "feature_names_in_", NUMERIC_SCALING_FEATURES)) == NUMERIC_SCALING_FEATURES
    )
    checks.append(("Test 2: models/scaler.pkl Reload & Transform", scaler_ok, f"output_shape={scaled_sample.shape}, features={len(NUMERIC_SCALING_FEATURES)}"))

    # 3. preprocessing_pipeline.pkl reload & prediction check
    pipe_obj = joblib.load(pipe_pkl)
    preds = pipe_obj.predict(raw_df[ALL_PREDICTOR_FEATURES].iloc[:5])
    pipe_ok = preds.shape == (5,) and bool(np.isfinite(preds).all())
    checks.append(("Test 3: models/preprocessing_pipeline.pkl Prediction", pipe_ok, f"preds_shape={preds.shape}"))

    # 4. Plots verification
    for idx, p in enumerate(
        [
            docs_png,
            plots_dir / "scaling_comparison.png",
            plots_dir / "distributions_before_after.png",
            plots_dir / "cv_comparison.png",
        ],
        start=4,
    ):
        ok, msg = _verify_png(p)
        checks.append((f"Test {idx}: Plot Verification ({p.parent.name}/{p.name})", ok, msg))

    # 5. Notebook verification
    if include_notebook:
        nb_path = root / "notebooks" / "scaling.ipynb"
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
            checks.append(("Test 8: Executed Notebook Integrity", nb_ok, f"{len(nb.cells)} cells, {len(code_cells)} code cells, errors={len(errors)}, mode={mode}"))
        except Exception as exc:
            checks.append(("Test 8: Executed Notebook Integrity", False, str(exc)))

    passed = sum(1 for _, ok, _ in checks if ok)
    failed = len(checks) - passed
    return passed, failed, checks


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="W2D4 Validation Suite")
    parser.add_argument("--execute-notebook", action="store_true", help="Re-execute scaling.ipynb via nbclient.")
    args = parser.parse_args()

    print("=" * 72)
    print("RUNNING W2D4 AUTOMATED VALIDATION SUITE")
    print("=" * 72)
    passed, failed, checks = validate_w2d4_artifacts(
        include_notebook=True, execute_notebook=args.execute_notebook
    )
    for name, ok, msg in checks:
        print(f"[{'PASSED' if ok else 'FAILED'}] {name}: {msg}")
    print("-" * 72)
    print(f"Total: {passed + failed} | Passed: {passed} | Failed: {failed}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
