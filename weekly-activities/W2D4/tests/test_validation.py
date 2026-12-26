"""Isolated integration tests for W2D4 pipeline and artifacts."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_validation import validate_w2d4_artifacts
from src.main import run_pipeline


def test_end_to_end_w2d4_pipeline_isolated(tmp_path):
    w2d3_csv = PROJECT_ROOT.parent / "W2D3" / "data" / "engineered_dataset.csv"
    rc = run_pipeline(base_dir=tmp_path, source_path=w2d3_csv)
    assert rc == 0

    passed, failed, _ = validate_w2d4_artifacts(base_dir=tmp_path, include_notebook=False)
    assert failed == 0
    assert passed == 7
