"""W2D1 — Feature Scaling Module (StandardScaler, MinMaxScaler, RobustScaler).

Fits all three scalers strictly on training data, transforms training and testing
subsets without leakage, computes before/after distributional statistics, and
provides an isolated mathematical outlier illustration without altering primary data.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

SCALING_COLUMNS: List[str] = ["age", "study_hrs", "assignments", "midterm"]


def compute_numeric_stats(df: pd.DataFrame, columns: List[str]) -> Dict[str, Dict[str, float]]:
    """Compute mean, std, median, IQR, min, and max for specified numerical columns."""
    stats: Dict[str, Dict[str, float]] = {}
    for col in columns:
        series = df[col].astype(float)
        q25 = float(np.percentile(series, 25))
        q75 = float(np.percentile(series, 75))
        stats[col] = {
            "mean": round(float(series.mean()), 4),
            "std": round(float(series.std(ddof=0)), 4),
            "median": round(float(series.median()), 4),
            "q25": round(q25, 4),
            "q75": round(q75, 4),
            "iqr": round(q75 - q25, 4),
            "min": round(float(series.min()), 4),
            "max": round(float(series.max()), 4),
        }
    return stats


def _isolated_outlier_sensitivity_demo() -> Dict[str, Any]:
    """Run an isolated toy demonstration showing how a single outlier impacts each scaler.

    Operates strictly on an isolated synthetic 1D array so the primary student
    dataset remains completely unmodified.
    """
    baseline = np.array([[3.5], [4.0], [4.5], [5.0], [5.5]])
    with_outlier = np.array([[3.5], [4.0], [4.5], [5.0], [40.0]])

    out: Dict[str, Any] = {
        "isolated_toy_demonstration": True,
        "note": "Isolated toy vectors used solely to illustrate outlier sensitivity without modifying student_performance.csv.",
        "baseline_values": baseline.ravel().tolist(),
        "outlier_values": with_outlier.ravel().tolist(),
        "results": {},
    }

    for name, cls in [
        ("StandardScaler", StandardScaler),
        ("MinMaxScaler", MinMaxScaler),
        ("RobustScaler", RobustScaler),
    ]:
        s_base = cls().fit_transform(baseline).ravel()
        s_out = cls().fit_transform(with_outlier).ravel()
        out["results"][name] = {
            "baseline_transformed": [round(float(v), 4) for v in s_base],
            "with_outlier_transformed": [round(float(v), 4) for v in s_out],
            "inlier_range_baseline": [round(float(s_base[:4].min()), 4), round(float(s_base[:4].max()), 4)],
            "inlier_range_with_outlier": [round(float(s_out[:4].min()), 4), round(float(s_out[:4].max()), 4)],
        }

    return out


def run_scaling_pipeline(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    columns: Optional[List[str]] = None,
    export_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Fit StandardScaler, MinMaxScaler, and RobustScaler on X_train only and transform."""
    cols = columns if columns is not None else SCALING_COLUMNS

    train_orig = X_train[cols].copy(deep=True)
    test_orig = X_test[cols].copy(deep=True)

    train_before_stats = compute_numeric_stats(train_orig, cols)
    test_before_stats = compute_numeric_stats(test_orig, cols)

    scalers_spec = {
        "standard": ("StandardScaler", StandardScaler()),
        "minmax": ("MinMaxScaler", MinMaxScaler(feature_range=(0, 1))),
        "robust": ("RobustScaler", RobustScaler()),
    }

    scaled_train_dfs: Dict[str, pd.DataFrame] = {}
    scaled_test_dfs: Dict[str, pd.DataFrame] = {}
    fitted_scalers: Dict[str, Any] = {}
    scaler_reports: Dict[str, Any] = {}

    for key, (label, scaler) in scalers_spec.items():
        train_arr = scaler.fit_transform(train_orig)
        test_arr = scaler.transform(test_orig)

        tr_df = pd.DataFrame(train_arr, columns=cols, index=train_orig.index)
        te_df = pd.DataFrame(test_arr, columns=cols, index=test_orig.index)

        scaled_train_dfs[key] = tr_df
        scaled_test_dfs[key] = te_df
        fitted_scalers[key] = scaler

        params: Dict[str, Any] = {}
        if key == "standard":
            params = {
                "fitted_mean": {c: round(float(v), 4) for c, v in zip(cols, scaler.mean_)},
                "fitted_scale_std": {c: round(float(v), 4) for c, v in zip(cols, scaler.scale_)},
            }
        elif key == "minmax":
            params = {
                "fitted_data_min": {c: round(float(v), 4) for c, v in zip(cols, scaler.data_min_)},
                "fitted_data_max": {c: round(float(v), 4) for c, v in zip(cols, scaler.data_max_)},
                "feature_range": [0, 1],
            }
        elif key == "robust":
            params = {
                "fitted_median_center": {c: round(float(v), 4) for c, v in zip(cols, scaler.center_)},
                "fitted_iqr_scale": {c: round(float(v), 4) for c, v in zip(cols, scaler.scale_)},
            }

        scaler_reports[key] = {
            "scaler_name": label,
            "fitted_on": "X_train only",
            "fitted_parameters": params,
            "train_after_stats": compute_numeric_stats(tr_df, cols),
            "test_after_stats": compute_numeric_stats(te_df, cols),
        }

    scaling_summary: Dict[str, Any] = {
        "scaled_columns": cols,
        "leakage_guard": {
            "split_before_fitting": True,
            "train_samples": int(len(train_orig)),
            "test_samples": int(len(test_orig)),
            "explanation": (
                "All three scalers are fit exclusively on X_train statistics (mean/std, "
                "min/max, median/IQR) and applied via .transform() to X_test."
            ),
        },
        "train_before_stats": train_before_stats,
        "test_before_stats": test_before_stats,
        "scalers": scaler_reports,
        "outlier_sensitivity_demo": _isolated_outlier_sensitivity_demo(),
    }

    if export_path is not None:
        export_path = Path(export_path)
        export_path.parent.mkdir(parents=True, exist_ok=True)
        with open(export_path, "w", encoding="utf-8") as f:
            json.dump(scaling_summary, f, indent=2)

    return {
        "summary": scaling_summary,
        "train_original": train_orig,
        "test_original": test_orig,
        "scaled_train": scaled_train_dfs,
        "scaled_test": scaled_test_dfs,
        "fitted_scalers": fitted_scalers,
    }
