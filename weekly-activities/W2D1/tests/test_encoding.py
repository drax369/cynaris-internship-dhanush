"""Pytest suite for LabelEncoder, OneHotEncoder, and OrdinalEncoder modules."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import VALID_GRADES
from src.encoding import (
    apply_label_encoding,
    apply_onehot_encoding,
    apply_ordinal_encoding,
)


def test_label_encoder_mapping_and_inverse(split_and_clean_data):
    g_tr = split_and_clean_data["grade_train"]
    g_te = split_and_clean_data["grade_test"]
    y_tr_enc, y_te_enc, le, summary = apply_label_encoding(g_tr, g_te)

    assert summary["label_mapping"] == {"A": 0, "B": 1, "C": 2, "F": 3}
    assert list(le.inverse_transform(y_tr_enc)) == list(g_tr.astype(str))
    assert list(le.inverse_transform(y_te_enc)) == list(g_te.astype(str))


def test_label_encoder_blocks_unseen_test_class_or_uses_expected_classes():
    g_tr = pd.Series(["B", "C", "F", "B"])
    g_te = pd.Series(["A", "F"])

    with pytest.raises(ValueError, match="absent from training"):
        apply_label_encoding(g_tr, g_te)

    _, te_enc, le, _ = apply_label_encoding(g_tr, g_te, expected_classes=VALID_GRADES)
    assert list(le.inverse_transform(te_enc)) == ["A", "F"]


def test_onehot_encoder_shape_and_unknown_category_handling(split_and_clean_data):
    X_tr_clean = split_and_clean_data["X_train_clean"]
    X_te_clean = split_and_clean_data["X_test_clean"]
    tr_ohe, te_ohe, ohe, summary = apply_onehot_encoding(X_tr_clean, X_te_clean)

    assert np.allclose(tr_ohe.sum(axis=1).values, 1.0)
    assert np.allclose(te_ohe.sum(axis=1).values, 1.0)
    assert tr_ohe.shape[1] == 4
    assert summary["handle_unknown"] == "ignore"

    unseen_df = pd.DataFrame({"student_profile": ["Totally_New_Profile", "Intensive_Consistent"]})
    transformed = ohe.transform(unseen_df)
    assert np.allclose(transformed[0], np.zeros(tr_ohe.shape[1]))
    assert np.isclose(transformed[1].sum(), 1.0)


def test_ordinal_encoder_preserves_explicit_domain_order(split_and_clean_data):
    X_tr_clean = split_and_clean_data["X_train_clean"]
    X_te_clean = split_and_clean_data["X_test_clean"]
    tr_ord, _, ord_enc, summary = apply_ordinal_encoding(X_tr_clean, X_te_clean)

    assert summary["category_mappings"]["assignment_band"] == {
        "low": 0,
        "medium": 1,
        "high": 2,
    }
    assert summary["category_mappings"]["age_group"] == {
        "19-21": 0,
        "22-24": 1,
        "25-27": 2,
    }

    for band, code in [("low", 0.0), ("medium", 1.0), ("high", 2.0)]:
        mask = X_tr_clean["assignment_band"] == band
        if mask.any():
            assert (tr_ord.loc[mask, "assignment_band_ord"] == code).all()

    unseen = pd.DataFrame({"assignment_band": ["unknown"], "age_group": ["99+"]})
    assert np.allclose(ord_enc.transform(unseen), np.array([[-1.0, -1.0]]))
