"""W3D3 Learning Exercise: Gini impurity, information gain, overfitting vs depth, and tree plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree


def gini_impurity(counts: Sequence[int]) -> float:
    """Compute Gini impurity 1 - sum(p_i^2) for class counts."""
    total = float(sum(counts))
    if total <= 0.0:
        raise ValueError("Total sample count must be positive.")
    probs = np.array(counts, dtype=float) / total
    return float(1.0 - np.sum(probs**2))


def shannon_entropy(counts: Sequence[int]) -> float:
    """Compute base-2 Shannon entropy -sum(p_i * log2(p_i))."""
    total = float(sum(counts))
    if total <= 0.0:
        raise ValueError("Total sample count must be positive.")
    probs = np.array(counts, dtype=float) / total
    nonzero = probs[probs > 0.0]
    return float(-np.sum(nonzero * np.log2(nonzero)))


def information_gain(parent_counts: Sequence[int], children_counts: List[Sequence[int]]) -> float:
    """Compute weighted entropy reduction (information gain) from parent split."""
    total_parent = float(sum(parent_counts))
    if total_parent <= 0.0:
        raise ValueError("Parent count must be positive.")
    parent_ent = shannon_entropy(parent_counts)
    weighted_child = sum((sum(ch) / total_parent) * shannon_entropy(ch) for ch in children_counts if sum(ch) > 0)
    return float(parent_ent - weighted_child)


def run_trees_learning_exercise(plots_dir: Path, random_state: int = 42) -> Dict[str, Any]:
    """Demonstrate Gini vs Entropy, depth overfitting control, and plot_tree interpretation."""
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Analytical split example
    ig_example = information_gain([50, 50], [[45, 5], [5, 45]])
    gini_example = gini_impurity([45, 5])

    # Overfitting sweep vs max_depth on Breast Cancer
    bc = load_breast_cancer(as_frame=True)
    X_train, X_test, y_train, y_test = train_test_split(
        bc.data, bc.target, test_size=0.2, random_state=random_state, stratify=bc.target
    )

    depths = list(range(1, 13))
    train_accs: List[float] = []
    test_accs: List[float] = []
    for d in depths:
        dt = DecisionTreeClassifier(max_depth=d, random_state=random_state)
        dt.fit(X_train, y_train)
        train_accs.append(round(float(accuracy_score(y_train, dt.predict(X_train))), 4))
        test_accs.append(round(float(accuracy_score(y_test, dt.predict(X_test))), 4))

    best_idx = int(np.argmax(test_accs))
    best_depth = depths[best_idx]

    # Plot 1: Impurity curves + Overfitting vs max_depth
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    p_grid = np.linspace(0.001, 0.999, 250)
    gini_curve = 2.0 * p_grid * (1.0 - p_grid)
    entropy_curve = -(p_grid * np.log2(p_grid) + (1.0 - p_grid) * np.log2(1.0 - p_grid))
    axes[0].plot(p_grid, gini_curve, label="Gini Impurity", linewidth=2.2, color="#4c72b0")
    axes[0].plot(p_grid, entropy_curve, label="Entropy (bits)", linewidth=2.2, color="#c44e52")
    axes[0].set_title("Binary Node Impurity Curves (p = Class 1 Proportion)")
    axes[0].set_xlabel("Positive Class Proportion p")
    axes[0].set_ylabel("Impurity")
    axes[0].legend()

    axes[1].plot(depths, train_accs, marker="o", label="Train Accuracy", color="#55a868")
    axes[1].plot(depths, test_accs, marker="s", label="Test Accuracy", color="#4c72b0")
    axes[1].axvline(best_depth, linestyle="--", color="gray", label=f"Best Test Depth ({best_depth})")
    axes[1].set_title("DecisionTree Overfitting Prevention via max_depth (Breast Cancer)")
    axes[1].set_xlabel("max_depth")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    fig.tight_layout()
    p1 = plots_dir / "w3d3_impurity_and_overfitting.png"
    fig.savefig(p1, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Plot 2: Pruned depth=3 interpretable tree diagram
    pruned_dt = DecisionTreeClassifier(max_depth=3, random_state=random_state)
    pruned_dt.fit(X_train, y_train)
    fig, ax = plt.subplots(figsize=(16, 7.5))
    plot_tree(
        pruned_dt,
        feature_names=list(bc.feature_names),
        class_names=list(bc.target_names),
        filled=True,
        rounded=True,
        fontsize=8,
        ax=ax,
    )
    ax.set_title("Interpretable Pruned Decision Tree (max_depth=3, Breast Cancer)")
    fig.tight_layout()
    p2 = plots_dir / "w3d3_sample_tree.png"
    fig.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "analytical_split_example": {
            "parent_counts": [50, 50],
            "children_counts": [[45, 5], [5, 45]],
            "information_gain_bits": round(ig_example, 4),
            "child_gini": round(gini_example, 4),
        },
        "depth_sweep": {
            "depths": depths,
            "train_accuracies": train_accs,
            "test_accuracies": test_accs,
            "best_test_depth": best_depth,
            "best_test_accuracy": test_accs[best_idx],
            "unpruned_max_depth_train_acc": train_accs[-1],
            "unpruned_max_depth_test_acc": test_accs[-1],
        },
        "plots": [str(p1), str(p2)],
    }
