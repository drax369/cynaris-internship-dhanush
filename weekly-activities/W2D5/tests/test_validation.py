"""Validation unit tests for W2D5 artifacts and error cases."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data_validation import validate_plot, validate_raw_titanic, validate_summary_json


def test_validate_raw_titanic_rejects_missing_file(tmp_path: Path):
    """Missing Titanic CSV raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        validate_raw_titanic(tmp_path / "missing.csv")


def test_validate_raw_titanic_rejects_missing_target(tmp_path: Path):
    """Dataset lacking survived column fails schema validation."""
    csv_path = tmp_path / "bad_titanic.csv"
    df = pd.DataFrame(np.zeros((891, 15)), columns=[f"c{i}" for i in range(15)])
    df.to_csv(csv_path, index=False)
    with pytest.raises(AssertionError, match="survived"):
        validate_raw_titanic(csv_path)


def test_validate_plot_rejects_blank_image(tmp_path: Path):
    """Solid white image fails pixel variance validation."""
    from PIL import Image

    blank = tmp_path / "blank.png"
    Image.new("RGB", (100, 100), color="white").save(blank)
    with pytest.raises(AssertionError, match="Blank"):
        validate_plot(blank)


def test_validate_summary_json_missing(tmp_path: Path):
    """Missing summary JSON raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        validate_summary_json(tmp_path / "missing.json")
