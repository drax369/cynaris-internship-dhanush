"""Integration & tmp_path isolation tests for W2D2 pipeline execution."""

import json
import shutil
import pandas as pd

from src.data_validation import validate_w2d2_artifacts
from src.main import run_pipeline


def test_end_to_end_pipeline_isolated_tmp_path(tmp_path, sample_raw_df):
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    sample_raw_df.to_csv(raw_dir / "sample_dataset.csv", index=False)

    rc = run_pipeline(base_dir=tmp_path)
    assert rc == 0

    passed, failed, _ = validate_w2d2_artifacts(base_dir=tmp_path, include_notebook=False)
    assert failed == 0
    assert passed == 6

    clean_root = pd.read_csv(tmp_path / "data" / "cleaned_dataset.csv")
    clean_proc = pd.read_csv(tmp_path / "data" / "processed" / "cleaned_dataset.csv")
    pd.testing.assert_frame_equal(clean_root, clean_proc)
    assert clean_root.isna().sum().sum() == 0

    report = json.loads((tmp_path / "data" / "processed" / "cleaning_report.json").read_text(encoding="utf-8"))
    assert "target_leakage_note" in report
    assert report["remaining_missing_values"] == 0
