"""W3D2 Learning Exercise: Sigmoid function, decision boundaries, binary & multiclass LogisticRegression."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Compute numerically stable logistic sigmoid 1 / (1 + exp(-z))."""
    clipped = np.clip(z, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def run_classification_learning_exercise(
    plots_dir: Path,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Demonstrate sigmoid, 2D decision boundary, binary Breast Cancer & multiclass Iris classification."""
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1. Binary LogisticRegression on Breast Cancer (30 numerical features)
    bc = load_breast_cancer(as_frame=True)
    X_bc_train, X_bc_test, y_bc_train, y_bc_test = train_test_split(
        bc.data, bc.target, test_size=0.2, random_state=random_state, stratify=bc.target
    )
    bc_pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=random_state))])
    bc_pipe.fit(X_bc_train, y_bc_train)
    bc_preds = bc_pipe.predict(X_bc_test)
    bc_probs = bc_pipe.predict_proba(X_bc_test)[:, 1]
    bc_cm = confusion_matrix(y_bc_test, bc_preds)

    # 2. Multiclass LogisticRegression on Iris (3 classes, 2 features for decision-boundary visualization + all 4 features for full metrics)
    iris = load_iris(as_frame=True)
    X_ir_train, X_ir_test, y_ir_train, y_ir_test = train_test_split(
        iris.data, iris.target, test_size=0.2, random_state=random_state, stratify=iris.target
    )
    ir_pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=random_state))])
    ir_pipe.fit(X_ir_train, y_ir_train)
    ir_preds = ir_pipe.predict(X_ir_test)
    ir_cm = confusion_matrix(y_ir_test, ir_preds)

    # Plot 1: Sigmoid curve + 2D Iris Petal Decision Boundary
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    z_grid = np.linspace(-8.0, 8.0, 300)
    axes[0].plot(z_grid, sigmoid(z_grid), color="#4c72b0", linewidth=2.5, label=r"$\sigma(z) = 1 / (1 + e^{-z})$")
    axes[0].axhline(0.5, linestyle="--", color="gray", linewidth=1, label="Decision Threshold (0.5)")
    axes[0].axvline(0.0, linestyle=":", color="gray", linewidth=1)
    axes[0].set_title("Logistic Sigmoid Activation Function")
    axes[0].set_xlabel("Log-odds z")
    axes[0].set_ylabel("Probability P(y=1 | x)")
    axes[0].legend()

    X_2d = iris.data[["petal length (cm)", "petal width (cm)"]].values
    y_2d = iris.target.values
    clf_2d = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=random_state))])
    clf_2d.fit(X_2d, y_2d)
    x_min, x_max = X_2d[:, 0].min() - 0.5, X_2d[:, 0].max() + 0.5
    y_min, y_max = X_2d[:, 1].min() - 0.5, X_2d[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200), np.linspace(y_min, y_max, 200))
    zz = clf_2d.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    axes[1].contourf(xx, yy, zz, alpha=0.25, cmap="viridis")
    scatter = axes[1].scatter(X_2d[:, 0], X_2d[:, 1], c=y_2d, cmap="viridis", edgecolor="black", s=40)
    axes[1].set_title("Multiclass LogisticRegression Decision Boundaries (Iris Petals)")
    axes[1].set_xlabel("Petal Length (cm)")
    axes[1].set_ylabel("Petal Width (cm)")
    axes[1].legend(*scatter.legend_elements(), title="Class")
    fig.tight_layout()
    p1 = plots_dir / "w3d2_sigmoid_and_boundaries.png"
    fig.savefig(p1, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Plot 2: Binary vs Multiclass Confusion Matrices
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    im0 = axes[0].imshow(bc_cm, cmap="Blues")
    axes[0].set_title("Binary Confusion Matrix (Breast Cancer)")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")
    for i in range(bc_cm.shape[0]):
        for j in range(bc_cm.shape[1]):
            axes[0].text(j, i, str(bc_cm[i, j]), ha="center", va="center", color="black", fontweight="bold")
    fig.colorbar(im0, ax=axes[0], fraction=0.046)

    im1 = axes[1].imshow(ir_cm, cmap="Greens")
    axes[1].set_title("Multiclass Confusion Matrix (Iris 3-Class)")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")
    for i in range(ir_cm.shape[0]):
        for j in range(ir_cm.shape[1]):
            axes[1].text(j, i, str(ir_cm[i, j]), ha="center", va="center", color="black", fontweight="bold")
    fig.colorbar(im1, ax=axes[1], fraction=0.046)
    fig.tight_layout()
    p2 = plots_dir / "w3d2_confusion_matrices.png"
    fig.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "binary_breast_cancer": {
            "accuracy": round(float(accuracy_score(y_bc_test, bc_preds)), 4),
            "precision": round(float(precision_score(y_bc_test, bc_preds)), 4),
            "recall": round(float(recall_score(y_bc_test, bc_preds)), 4),
            "f1": round(float(f1_score(y_bc_test, bc_preds)), 4),
            "roc_auc": round(float(roc_auc_score(y_bc_test, bc_probs)), 4),
            "confusion_matrix": bc_cm.tolist(),
        },
        "multiclass_iris": {
            "accuracy": round(float(accuracy_score(y_ir_test, ir_preds)), 4),
            "f1_macro": round(float(f1_score(y_ir_test, ir_preds, average="macro")), 4),
            "confusion_matrix": ir_cm.tolist(),
        },
        "plots": [str(p1), str(p2)],
    }
