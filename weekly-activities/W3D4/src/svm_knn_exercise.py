"""W3D4 Learning Exercise: SVM, KNN scaling requirements, hyperparameters & RandomForest bagging."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


def run_svm_knn_learning_exercise(plots_dir: Path, random_state: int = 42) -> Dict[str, Any]:
    """Demonstrate scaling necessity for SVM/KNN, hyperparameter sensitivity, and RF bagging."""
    plots_dir.mkdir(parents=True, exist_ok=True)

    bc = load_breast_cancer(as_frame=True)
    X_train, X_test, y_train, y_test = train_test_split(
        bc.data, bc.target, test_size=0.2, random_state=random_state, stratify=bc.target
    )

    # 1. Scaling comparison for SVC(RBF) & KNN(k=5)
    unscaled_svc = SVC(kernel="rbf", C=1.0, random_state=random_state).fit(X_train, y_train)
    scaled_svc = Pipeline([("scaler", StandardScaler()), ("svc", SVC(kernel="rbf", C=1.0, random_state=random_state))]).fit(X_train, y_train)

    unscaled_knn = KNeighborsClassifier(n_neighbors=5).fit(X_train, y_train)
    scaled_knn = Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier(n_neighbors=5))]).fit(X_train, y_train)

    scaling_scores = {
        "SVC_RBF_unscaled_acc": round(float(accuracy_score(y_test, unscaled_svc.predict(X_test))), 4),
        "SVC_RBF_scaled_acc": round(float(accuracy_score(y_test, scaled_svc.predict(X_test))), 4),
        "KNN_k5_unscaled_acc": round(float(accuracy_score(y_test, unscaled_knn.predict(X_test))), 4),
        "KNN_k5_scaled_acc": round(float(accuracy_score(y_test, scaled_knn.predict(X_test))), 4),
    }

    # 2. KNN k-sweep (scaled)
    k_values = [1, 3, 5, 7, 9, 11, 15]
    k_accs: List[float] = []
    for k in k_values:
        p = Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier(n_neighbors=k))]).fit(X_train, y_train)
        k_accs.append(round(float(accuracy_score(y_test, p.predict(X_test))), 4))

    # 3. Single Tree vs Bagging vs Random Forest (random feature subspace)
    single_tree = DecisionTreeClassifier(random_state=random_state).fit(X_train, y_train)
    bagging = BaggingClassifier(estimator=DecisionTreeClassifier(random_state=random_state), n_estimators=100, random_state=random_state).fit(X_train, y_train)
    rf = RandomForestClassifier(n_estimators=100, max_features="sqrt", random_state=random_state).fit(X_train, y_train)

    ensemble_scores = {
        "SingleDecisionTree_acc": round(float(accuracy_score(y_test, single_tree.predict(X_test))), 4),
        "BaggingClassifier_acc": round(float(accuracy_score(y_test, bagging.predict(X_test))), 4),
        "RandomForest_sqrt_acc": round(float(accuracy_score(y_test, rf.predict(X_test))), 4),
    }

    # Plot scaling & k-sweep
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    labels = ["SVC (Unscaled)", "SVC (Scaled)", "KNN k=5 (Unscaled)", "KNN k=5 (Scaled)"]
    vals = [
        scaling_scores["SVC_RBF_unscaled_acc"],
        scaling_scores["SVC_RBF_scaled_acc"],
        scaling_scores["KNN_k5_unscaled_acc"],
        scaling_scores["KNN_k5_scaled_acc"],
    ]
    colors = ["#d9534f", "#2ca02c", "#d9534f", "#2ca02c"]
    axes[0].bar(labels, vals, color=colors)
    axes[0].set_ylim(0.85, 1.01)
    axes[0].set_title("Impact of StandardScaler on Distance/Margin Models (Breast Cancer)")
    axes[0].set_ylabel("Test Accuracy")
    axes[0].tick_params(axis="x", rotation=15)
    for idx, val in enumerate(vals):
        axes[0].text(idx, val + 0.003, f"{val:.4f}", ha="center", fontweight="bold", fontsize=9)

    axes[1].plot(k_values, k_accs, marker="o", color="#4c72b0", linewidth=2)
    axes[1].set_title("Scaled KNN Accuracy Across n_neighbors (Breast Cancer)")
    axes[1].set_xlabel("k (n_neighbors)")
    axes[1].set_ylabel("Test Accuracy")
    axes[1].set_xticks(k_values)
    fig.tight_layout()
    p1 = plots_dir / "w3d4_svm_knn_scaling_impact.png"
    fig.savefig(p1, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "scaling_impact": scaling_scores,
        "knn_k_sweep": dict(zip(k_values, k_accs)),
        "bagging_vs_rf": ensemble_scores,
        "plots": [str(p1)],
    }
