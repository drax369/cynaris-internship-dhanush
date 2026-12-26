"""W3D1 Learning Exercise: LinearRegression, Ridge, and Lasso on scikit-learn Diabetes."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sns.set_theme(style="whitegrid", context="notebook")


def run_regression_learning_exercise(
    plots_dir: Path,
    processed_dir: Path,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Train LinearRegression, Ridge, and Lasso on real offline Diabetes data and save plots."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_diabetes(as_frame=True)
    X: pd.DataFrame = dataset.data
    y: pd.Series = dataset.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )

    models = {
        "LinearRegression": Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]),
        "Ridge(alpha=1.0)": Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0, random_state=random_state))]),
        "Lasso(alpha=0.1)": Pipeline([("scaler", StandardScaler()), ("model", Lasso(alpha=0.1, random_state=random_state, max_iter=5000))]),
    }

    rows: List[Dict[str, Any]] = []
    predictions_map: Dict[str, np.ndarray] = {}
    linear_details: Dict[str, Any] = {}

    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        predictions_map[name] = preds

        mse = float(mean_squared_error(y_test, preds))
        rmse = float(np.sqrt(mse))
        mae = float(mean_absolute_error(y_test, preds))
        r2 = float(r2_score(y_test, preds))
        rows.append(
            {
                "model": name,
                "mse": round(mse, 4),
                "rmse": round(rmse, 4),
                "mae": round(mae, 4),
                "r2": round(r2, 4),
            }
        )

        if name == "LinearRegression":
            reg = pipe.named_steps["model"]
            coef_map = {
                col: round(float(val), 4)
                for col, val in zip(X.columns, reg.coef_)
            }
            linear_details = {
                "intercept": round(float(reg.intercept_), 4),
                "standardized_coefficients": coef_map,
            }

    comparison_df = pd.DataFrame(rows)
    comparison_csv = processed_dir / "diabetes_regression_comparison.csv"
    comparison_df.to_csv(comparison_csv, index=False)

    # Plot 1: Predicted vs Actual for LinearRegression
    lr_preds = predictions_map["LinearRegression"]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.scatter(y_test, lr_preds, alpha=0.75, color="#4c72b0", edgecolor="white", linewidth=0.5)
    lims = [min(float(y_test.min()), float(lr_preds.min())), max(float(y_test.max()), float(lr_preds.max()))]
    ax.plot(lims, lims, "r--", linewidth=1.5, label="Ideal y = y_hat")
    ax.set_title("Diabetes Learning Exercise: Predicted vs Actual (LinearRegression)")
    ax.set_xlabel("Actual Disease Progression Target")
    ax.set_ylabel("Predicted Target")
    ax.legend()
    fig.tight_layout()
    p1 = plots_dir / "w3d1_predicted_vs_actual.png"
    fig.savefig(p1, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Plot 2: Residuals across OLS, Ridge, and Lasso
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    colors = ["#4c72b0", "#55a868", "#c44e52"]
    for ax, (name, preds), color in zip(axes, predictions_map.items(), colors):
        residuals = y_test.values - preds
        ax.scatter(preds, residuals, alpha=0.75, color=color, edgecolor="white", linewidth=0.5)
        ax.axhline(0.0, color="black", linestyle="--", linewidth=1.2)
        ax.set_title(f"{name} Residuals")
        ax.set_xlabel("Predicted Target")
    axes[0].set_ylabel("Residual (Actual - Predicted)")
    fig.tight_layout()
    p2 = plots_dir / "w3d1_residuals_comparison.png"
    fig.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "dataset": "sklearn.datasets.load_diabetes (offline real dataset)",
        "shape": [int(X.shape[0]), int(X.shape[1])],
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "linear_regression": linear_details,
        "comparison": rows,
        "comparison_csv": str(comparison_csv),
        "plots": [str(p1), str(p2)],
    }
