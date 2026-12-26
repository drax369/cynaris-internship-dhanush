"""Isolated end-to-end integration tests for W2D3."""

import json
from pathlib import Path
import sys
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_validation import validate_w2d3_artifacts
from src.main import run_pipeline


def test_end_to_end_w2d3_pipeline_isolated(tmp_path):
    w2d2_csv = PROJECT_ROOT.parent / "W2D2" / "data" / "cleaned_dataset.csv"
    rc = run_pipeline(base_dir=tmp_path, source_path=w2d2_csv)
    assert rc == 0

    passed, failed, _ = validate_w2d3_artifacts(base_dir=tmp_path, include_notebook=False)
    assert failed == 0
    assert passed == 5

    df_root = pd.read_csv(tmp_path / "data" / "engineered_dataset.csv")
    df_proc = pd.read_csv(tmp_path / "data" / "processed" / "engineered_dataset.csv")
    pd.testing.assert_frame_equal(df_root, df_proc)
    assert df_root.shape == (80, 13)

    rep = json.loads((tmp_path / "data" / "processed" / "feature_engineering_summary.json").read_text(encoding="utf-8"))
    assert "SMOTE" in rep["task_mismatch_note"]
    assert rep["remaining_missing_values"] == 0
