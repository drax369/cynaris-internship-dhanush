"""Unit tests verifying train-only scaler fitting, target isolation, leakage proof, and CV."""

from pathlib import Path
import sys
import joblib
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import (
    ALL_PREDICTOR_FEATURES,
    NUMERIC_SCALING_FEATURES,
    load_engineered_dataset,
)
from src.scaling_pipeline import (
    build_modeling_pipeline,
    run_scaling_and_cv_workflow,
    split_predictors_and_target,
)


def test_split_excludes_target_and_grade_and_validates_test_size():
    df = load_engineered_dataset(base_dir=PROJECT_ROOT)
    X_tr, X_te, y_tr, y_te = split_predictors_and_target(df, test_size=0.2, random_state=42)

    assert X_tr.shape == (64, len(ALL_PREDICTOR_FEATURES))
    assert X_te.shape == (16, len(ALL_PREDICTOR_FEATURES))
    assert "final_score" not in X_tr.columns
    assert "grade" not in X_tr.columns
    assert y_tr.name == "final_score"

    for bad_ts in [0.0, 1.0, -0.2, True]:
        with pytest.raises(ValueError, match="test_size"):
            split_predictors_and_target(df, test_size=bad_ts)


def test_scalers_fit_on_train_only_and_detect_full_dataset_leakage():
    df = load_engineered_dataset(base_dir=PROJECT_ROOT)
    res = run_scaling_and_cv_workflow(df, models_dir=None, report_path=None)

    std_tr = res["scaled_train"]["standard"]
    assert np.allclose(std_tr.mean(axis=0).values, 0.0, atol=1e-7)
    assert np.allclose(std_tr.std(axis=0, ddof=0).values, 1.0, atol=1e-7)

    mm_tr = res["scaled_train"]["minmax"]
    assert np.allclose(mm_tr.min(axis=0).values, 0.0, atol=1e-7)
    assert np.allclose(mm_tr.max(axis=0).values, 1.0, atol=1e-7)

    rob_tr = res["scaled_train"]["robust"]
    assert np.allclose(rob_tr.median(axis=0).values, 0.0, atol=1e-7)

    # Modifying test set must never alter train scaling parameters
    df_mod = df.copy()
    X_tr, X_te, _, _ = split_predictors_and_target(df, test_size=0.2, random_state=42)
    test_idx = X_te.index[0]
    df_mod.loc[test_idx, "midterm"] = 9999.0
    res_mod = run_scaling_and_cv_workflow(df_mod, models_dir=None, report_path=None)
    np.testing.assert_allclose(res["scaled_train"]["standard"].values, res_mod["scaled_train"]["standard"].values)

    # Mean drift between full-dataset scaler and train-only scaler proves leakage exists if split omitted
    drifts = res["summary"]["leakage_demonstration"]["standard_scaler_mean_drift_abs"]
    assert any(v > 0.0 for v in drifts.values())


def test_pipeline_persistence_and_cv_outputs(tmp_path):
    df = load_engineered_dataset(base_dir=PROJECT_ROOT)
    res = run_scaling_and_cv_workflow(
        df, models_dir=tmp_path / "models", report_path=tmp_path / "report.json"
    )
    loaded_scaler = joblib.load(tmp_path / "models" / "scaler.pkl")
    loaded_pipe = joblib.load(tmp_path / "models" / "preprocessing_pipeline.pkl")

    sample_num = df[NUMERIC_SCALING_FEATURES].iloc[:4]
    np.testing.assert_allclose(
        loaded_scaler.transform(sample_num),
        res["fitted_scaler"].transform(sample_num),
    )

    sample_full = df[ALL_PREDICTOR_FEATURES].iloc[:4]
    np.testing.assert_allclose(
        loaded_pipe.predict(sample_full),
        res["fitted_pipeline"].predict(sample_full),
    )
    assert res["summary"]["target_scaled"] is False
