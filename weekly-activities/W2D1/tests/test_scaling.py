"""Pytest suite verifying scaler distributional properties, train isolation, and zero-variance columns."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.scaling import SCALING_COLUMNS, run_scaling_pipeline


def test_scaler_output_statistical_properties(split_and_clean_data):
    X_tr_clean = split_and_clean_data["X_train_clean"]
    X_te_clean = split_and_clean_data["X_test_clean"]
    res = run_scaling_pipeline(X_tr_clean, X_te_clean, columns=SCALING_COLUMNS)

    std_tr = res["scaled_train"]["standard"]
    assert np.allclose(std_tr.mean(axis=0).values, 0.0, atol=1e-7)
    assert np.allclose(std_tr.std(axis=0, ddof=0).values, 1.0, atol=1e-7)

    mm_tr = res["scaled_train"]["minmax"]
    assert np.allclose(mm_tr.min(axis=0).values, 0.0, atol=1e-7)
    assert np.allclose(mm_tr.max(axis=0).values, 1.0, atol=1e-7)

    rob_tr = res["scaled_train"]["robust"]
    assert np.allclose(rob_tr.median(axis=0).values, 0.0, atol=1e-7)
    q75 = np.percentile(rob_tr.values, 75, axis=0)
    q25 = np.percentile(rob_tr.values, 25, axis=0)
    assert np.allclose(q75 - q25, 1.0, atol=1e-7)


def test_train_only_fitting_isolation_from_test_set(split_and_clean_data):
    X_tr_clean = split_and_clean_data["X_train_clean"]
    X_te_clean = split_and_clean_data["X_test_clean"]
    res_baseline = run_scaling_pipeline(X_tr_clean, X_te_clean, columns=SCALING_COLUMNS)

    X_te_perturbed = X_te_clean.copy(deep=True)
    X_te_perturbed.iloc[0, X_te_perturbed.columns.get_loc("midterm")] = 9999.0
    res_perturbed = run_scaling_pipeline(X_tr_clean, X_te_perturbed, columns=SCALING_COLUMNS)

    for key in ["standard", "minmax", "robust"]:
        assert np.allclose(
            res_baseline["scaled_train"][key].values,
            res_perturbed["scaled_train"][key].values,
        )
    assert (
        res_baseline["summary"]["scalers"]["standard"]["fitted_parameters"]
        == res_perturbed["summary"]["scalers"]["standard"]["fitted_parameters"]
    )
    assert res_perturbed["scaled_test"]["minmax"]["midterm"].max() > 10.0


def test_zero_variance_constant_column_scaling_is_finite():
    X_tr_const = pd.DataFrame(
        {"age": [20, 20, 20, 20], "study_hrs": [2.0, 4.0, 6.0, 8.0]}
    )
    X_te_const = pd.DataFrame({"age": [20, 25], "study_hrs": [3.0, 7.0]})

    res = run_scaling_pipeline(X_tr_const, X_te_const, columns=["age", "study_hrs"])
    for key in ["standard", "minmax", "robust"]:
        tr_vals = res["scaled_train"][key].values
        te_vals = res["scaled_test"][key].values
        assert np.isfinite(tr_vals).all()
        assert np.isfinite(te_vals).all()
        assert np.allclose(res["scaled_train"][key]["age"].values, 0.0)
