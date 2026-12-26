"""IBM AIF360 fairness audit and Reweighing bias mitigation for UCI Adult Income."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from aif360.algorithms.preprocessing import Reweighing
from aif360.datasets import BinaryLabelDataset
from aif360.metrics import BinaryLabelDatasetMetric, ClassificationMetric
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .adult_income_pipeline import evaluate_binary_predictions, train_adult_income_classifier

PRIVILEGED_GROUPS: List[Dict[str, float]] = [{"sex_binary": 1.0}]
UNPRIVILEGED_GROUPS: List[Dict[str, float]] = [{"sex_binary": 0.0}]


def build_aif360_dataset(
    sex_binary: pd.Series | np.ndarray,
    income_labels: pd.Series | np.ndarray,
    scores: np.ndarray | None = None,
) -> BinaryLabelDataset:
    """Create minimal AIF360 BinaryLabelDataset with explicit sex_binary protected attribute."""
    df = pd.DataFrame(
        {
            "sex_binary": np.asarray(sex_binary, dtype=float),
            "income_binary": np.asarray(income_labels, dtype=float),
        }
    )
    dataset = BinaryLabelDataset(
        df=df,
        label_names=["income_binary"],
        protected_attribute_names=["sex_binary"],
        favorable_label=1.0,
        unfavorable_label=0.0,
    )
    if scores is not None:
        dataset.scores = np.asarray(scores, dtype=float).reshape(-1, 1)
    return dataset


def compute_dataset_ground_truth_fairness(
    sex_binary: pd.Series | np.ndarray,
    y_true: pd.Series | np.ndarray,
) -> Dict[str, float]:
    """Compute base rates, disparate impact, and statistical parity on true dataset labels."""
    ds = build_aif360_dataset(sex_binary=sex_binary, income_labels=y_true)
    metric = BinaryLabelDatasetMetric(
        ds,
        unprivileged_groups=UNPRIVILEGED_GROUPS,
        privileged_groups=PRIVILEGED_GROUPS,
    )
    return {
        "privileged_base_rate": round(float(metric.base_rate(privileged=True)), 4),
        "unprivileged_base_rate": round(float(metric.base_rate(privileged=False)), 4),
        "disparate_impact": round(float(metric.disparate_impact()), 4),
        "statistical_parity_difference": round(float(metric.statistical_parity_difference()), 4),
    }


def compute_classification_fairness_metrics(
    dataset_true: BinaryLabelDataset,
    sex_binary: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> Dict[str, float]:
    """Evaluate AIF360 ClassificationMetric values on untouched test predictions."""
    dataset_pred = build_aif360_dataset(
        sex_binary=sex_binary,
        income_labels=y_pred,
        scores=y_prob,
    )
    cm = ClassificationMetric(
        dataset_true,
        dataset_pred,
        unprivileged_groups=UNPRIVILEGED_GROUPS,
        privileged_groups=PRIVILEGED_GROUPS,
    )
    return {
        "disparate_impact": round(float(cm.disparate_impact()), 4),
        "statistical_parity_difference": round(float(cm.statistical_parity_difference()), 4),
        "equal_opportunity_difference": round(float(cm.equal_opportunity_difference()), 4),
        "average_odds_difference": round(float(cm.average_odds_difference()), 4),
        "privileged_selection_rate": round(float(cm.selection_rate(privileged=True)), 4),
        "unprivileged_selection_rate": round(float(cm.selection_rate(privileged=False)), 4),
        "privileged_tpr": round(float(cm.true_positive_rate(privileged=True)), 4),
        "unprivileged_tpr": round(float(cm.true_positive_rate(privileged=False)), 4),
    }


def run_fairness_audit_and_reweighing(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    sex_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    sex_test: pd.Series,
    baseline_result: Dict[str, Any],
    models_dir: Path,
    plots_dir: Path,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Run AIF360 fairness audit before mitigation, apply training-only Reweighing, and compare."""
    ds_train_true = build_aif360_dataset(sex_binary=sex_train, income_labels=y_train)
    ds_test_true = build_aif360_dataset(sex_binary=sex_test, income_labels=y_test)

    ground_truth_train = compute_dataset_ground_truth_fairness(sex_train, y_train)
    ground_truth_test = compute_dataset_ground_truth_fairness(sex_test, y_test)

    baseline_fairness = compute_classification_fairness_metrics(
        dataset_true=ds_test_true,
        sex_binary=sex_test,
        y_pred=baseline_result["y_pred"],
        y_prob=baseline_result["y_prob"],
    )

    # Fit Reweighing strictly on training BinaryLabelDataset; never expose test data to mitigation fitter.
    rw = Reweighing(
        unprivileged_groups=UNPRIVILEGED_GROUPS,
        privileged_groups=PRIVILEGED_GROUPS,
    )
    ds_train_reweighted = rw.fit_transform(ds_train_true)
    sample_weights = ds_train_reweighted.instance_weights.copy()

    weight_summary: Dict[str, float] = {}
    for sex_val, sex_name in [(1, "Male"), (0, "Female")]:
        for inc_val, inc_name in [(1, "gt50K"), (0, "le50K")]:
            mask = (sex_train.to_numpy() == sex_val) & (y_train.to_numpy() == inc_val)
            weight_summary[f"{sex_name}_{inc_name}"] = round(float(np.mean(sample_weights[mask])), 4)

    mitigated_result = train_adult_income_classifier(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        sample_weight=sample_weights,
        random_state=random_state,
        save_path=Path(models_dir) / "adult_reweighted_logreg.pkl",
    )
    mitigated_fairness = compute_classification_fairness_metrics(
        dataset_true=ds_test_true,
        sex_binary=sex_test,
        y_pred=mitigated_result["y_pred"],
        y_prob=mitigated_result["y_prob"],
    )

    comparison_df = pd.DataFrame(
        [
            {
                "stage": "Baseline LogisticRegression",
                **{k: baseline_result["metrics"][k] for k in ["accuracy", "precision", "recall", "f1", "roc_auc"]},
                **baseline_fairness,
            },
            {
                "stage": "Reweighed LogisticRegression",
                **{k: mitigated_result["metrics"][k] for k in ["accuracy", "precision", "recall", "f1", "roc_auc"]},
                **mitigated_fairness,
            },
        ]
    )

    plot_paths = _plot_fairness_comparisons(
        baseline_metrics=baseline_result["metrics"],
        mitigated_metrics=mitigated_result["metrics"],
        baseline_fairness=baseline_fairness,
        mitigated_fairness=mitigated_fairness,
        plots_dir=Path(plots_dir),
    )

    return {
        "ground_truth_train": ground_truth_train,
        "ground_truth_test": ground_truth_test,
        "reweighing_subgroup_weights": weight_summary,
        "sample_weight_stats": {
            "min": round(float(sample_weights.min()), 4),
            "max": round(float(sample_weights.max()), 4),
            "mean": round(float(sample_weights.mean()), 4),
            "std": round(float(sample_weights.std()), 4),
        },
        "baseline_metrics": baseline_result["metrics"],
        "baseline_fairness": baseline_fairness,
        "mitigated_metrics": mitigated_result["metrics"],
        "mitigated_fairness": mitigated_fairness,
        "mitigated_pipeline": mitigated_result["pipeline"],
        "comparison_df": comparison_df,
        "plot_paths": plot_paths,
        "eighty_percent_heuristic_note": (
            "The 80% rule (Disparate Impact >= 0.80) is used as a regulatory/audit screening heuristic, "
            "not definitive proof of legal fairness or causal non-discrimination."
        ),
    }


def _plot_fairness_comparisons(
    baseline_metrics: Dict[str, Any],
    mitigated_metrics: Dict[str, Any],
    baseline_fairness: Dict[str, float],
    mitigated_fairness: Dict[str, float],
    plots_dir: Path,
) -> Dict[str, str]:
    """Generate before-vs-after fairness metrics and utility trade-off comparison plots."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams["figure.dpi"] = 140

    # Plot 1: Fairness metrics before vs after Reweighing
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    di_vals = [baseline_fairness["disparate_impact"], mitigated_fairness["disparate_impact"]]
    bars0 = axes[0].bar(["Baseline LR", "Reweighed LR"], di_vals, color=["#c0392b", "#2471a3"], width=0.52)
    axes[0].axhline(0.80, color="#27ae60", linestyle="--", linewidth=1.6, label="80% Heuristic Threshold (0.80)")
    axes[0].axhline(1.00, color="#1f2937", linestyle=":", linewidth=1.2, label="Exact Parity Ratio (1.00)")
    axes[0].set_ylim(0, max(1.18, max(di_vals) + 0.15))
    axes[0].set_title("Disparate Impact Ratio (Sex: Female / Male)")
    axes[0].set_ylabel("Disparate Impact Ratio")
    axes[0].legend(loc="lower right", fontsize=8.5)
    axes[0].grid(axis="y", alpha=0.25)
    for bar, val in zip(bars0, di_vals):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 0.02, f"{val:.3f}", ha="center", va="bottom", fontweight="bold")

    diff_names = ["Statistical Parity\nDiff", "Equal Opportunity\nDiff", "Average Odds\nDiff"]
    diff_keys = ["statistical_parity_difference", "equal_opportunity_difference", "average_odds_difference"]
    x = np.arange(len(diff_names))
    w = 0.34
    base_diffs = [baseline_fairness[k] for k in diff_keys]
    mit_diffs = [mitigated_fairness[k] for k in diff_keys]
    b1 = axes[1].bar(x - w / 2, base_diffs, width=w, color="#c0392b", label="Baseline LR")
    b2 = axes[1].bar(x + w / 2, mit_diffs, width=w, color="#2471a3", label="Reweighed LR")
    axes[1].axhline(0.0, color="#1f2937", linestyle="--", linewidth=1.4, label="Ideal Parity (0.0)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(diff_names, fontsize=9)
    axes[1].set_title("Group Difference Metrics (Unprivileged - Privileged)")
    axes[1].set_ylabel("Difference Value")
    axes[1].legend(loc="lower right", fontsize=8.5)
    axes[1].grid(axis="y", alpha=0.25)
    for bar, val in list(zip(b1, base_diffs)) + list(zip(b2, mit_diffs)):
        offset = 0.008 if val >= 0 else -0.018
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + offset, f"{val:.3f}", ha="center", fontsize=8)

    fig.suptitle("UCI Adult Income Fairness Audit — Baseline vs AIF360 Reweighing", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fairness_plot = plots_dir / "fairness_before_after_metrics.png"
    fig.savefig(fairness_plot, bbox_inches="tight")
    plt.close(fig)

    # Plot 2: Fairness-utility trade-off & subgroup selection rates
    fig2, axes2 = plt.subplots(1, 2, figsize=(12, 4.8))
    util_keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    util_labels = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    x2 = np.arange(len(util_keys))
    ub1 = axes2[0].bar(x2 - w / 2, [baseline_metrics[k] for k in util_keys], width=w, color="#566573", label="Baseline LR")
    ub2 = axes2[0].bar(x2 + w / 2, [mitigated_metrics[k] for k in util_keys], width=w, color="#1f618d", label="Reweighed LR")
    axes2[0].set_ylim(0.50, 0.96)
    axes2[0].set_xticks(x2)
    axes2[0].set_xticklabels(util_labels, fontsize=9)
    axes2[0].set_title("Predictive Utility Metrics (Untouched Test Set)")
    axes2[0].set_ylabel("Score")
    axes2[0].legend(loc="lower right", fontsize=8.5)
    axes2[0].grid(axis="y", alpha=0.25)
    for bar in list(ub1) + list(ub2):
        val = bar.get_height()
        axes2[0].text(bar.get_x() + bar.get_width() / 2, val + 0.008, f"{val:.3f}", ha="center", fontsize=7.5, rotation=90)

    sel_labels = ["Male Predicted >50K", "Female Predicted >50K"]
    x3 = np.arange(2)
    sb1 = axes2[1].bar(
        x3 - w / 2,
        [baseline_fairness["privileged_selection_rate"], baseline_fairness["unprivileged_selection_rate"]],
        width=w,
        color="#c0392b",
        label="Baseline LR",
    )
    sb2 = axes2[1].bar(
        x3 + w / 2,
        [mitigated_fairness["privileged_selection_rate"], mitigated_fairness["unprivileged_selection_rate"]],
        width=w,
        color="#2471a3",
        label="Reweighed LR",
    )
    axes2[1].set_ylim(0, 0.35)
    axes2[1].set_xticks(x3)
    axes2[1].set_xticklabels(sel_labels, fontsize=9.5)
    axes2[1].set_title("Positive Outcome Selection Rate by Sex Subgroup")
    axes2[1].set_ylabel("Predicted Positive Rate P(y_hat = >50K)")
    axes2[1].legend(loc="upper right", fontsize=8.5)
    axes2[1].grid(axis="y", alpha=0.25)
    for bar in list(sb1) + list(sb2):
        val = bar.get_height()
        axes2[1].text(bar.get_x() + bar.get_width() / 2, val + 0.007, f"{val:.3f}", ha="center", fontsize=8.5, fontweight="bold")

    fig2.suptitle("Fairness vs Predictive Utility Trade-Off After Training-Only Reweighing", fontsize=12.5, fontweight="bold")
    fig2.tight_layout()
    tradeoff_plot = plots_dir / "fairness_vs_utility_tradeoff.png"
    fig2.savefig(tradeoff_plot, bbox_inches="tight")
    plt.close(fig2)

    return {
        "fairness_before_after_metrics": str(fairness_plot),
        "fairness_vs_utility_tradeoff": str(tradeoff_plot),
    }
