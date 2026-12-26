"""Pytest suite covering W4D6 Adult Income fairness audit, Reweighing, SHAP, Model Card, and India case."""

from __future__ import annotations

import json
from pathlib import Path

from aif360.algorithms.preprocessing import Reweighing
import numpy as np
import pandas as pd

from src.adult_income_pipeline import (
    load_and_profile_adult_data,
    split_adult_data,
    train_adult_income_classifier,
)
from src.explainability import explain_adult_logistic_model
from src.fairness_audit import (
    PRIVILEGED_GROUPS,
    UNPRIVILEGED_GROUPS,
    build_aif360_dataset,
    compute_classification_fairness_metrics,
)
from src.india_bias_case import write_india_bias_case
from src.model_card import REQUIRED_CARD_SECTIONS, generate_model_card_pdf, validate_model_card_pdf

W4D6_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = W4D6_DIR.parents[1]


def test_adult_dataset_schema_and_cleaning_profile() -> None:
    """Verify UCI Adult dataset provenance, '?' missing handling, deduplication, and binary encodings."""
    clean_df, profile = load_and_profile_adult_data(W4D6_DIR / "data" / "raw")
    assert profile["raw_shape"][0] == 48842
    assert profile["exact_duplicates_removed"] == 52
    assert len(clean_df) == 48790
    assert set(clean_df["income_binary"].unique()) == {0, 1}
    assert set(clean_df["sex_binary"].unique()) == {0, 1}
    assert set(profile["raw_missing_question_mark_counts"].keys()) == {"workclass", "occupation", "native_country"}


def test_aif360_reweighing_weights_and_pipeline_isolation() -> None:
    """Verify training-only Reweighing alters weights non-trivially and improves Disparate Impact."""
    clean_df, _ = load_and_profile_adult_data(W4D6_DIR / "data" / "raw")
    X_train, X_test, y_train, y_test, sex_train, sex_test = split_adult_data(clean_df)

    ds_train = build_aif360_dataset(sex_train, y_train)
    ds_test = build_aif360_dataset(sex_test, y_test)

    rw = Reweighing(unprivileged_groups=UNPRIVILEGED_GROUPS, privileged_groups=PRIVILEGED_GROUPS)
    ds_rw = rw.fit_transform(ds_train)
    weights = ds_rw.instance_weights
    assert weights.shape == (len(X_train),)
    assert float(weights.max() - weights.min()) > 0.5
    assert np.isclose(float(weights.mean()), 1.0, atol=1e-3)

    base = train_adult_income_classifier(X_train, y_train, X_test, y_test, random_state=42)
    mit = train_adult_income_classifier(X_train, y_train, X_test, y_test, sample_weight=weights, random_state=42)

    base_fair = compute_classification_fairness_metrics(ds_test, sex_test, base["y_pred"], base["y_prob"])
    mit_fair = compute_classification_fairness_metrics(ds_test, sex_test, mit["y_pred"], mit["y_prob"])

    assert mit_fair["disparate_impact"] > base_fair["disparate_impact"]
    assert abs(mit_fair["statistical_parity_difference"]) < abs(base_fair["statistical_parity_difference"])
    assert mit["metrics"]["roc_auc"] > 0.85


def test_shap_linear_explainer_alignment_and_plots(tmp_path: Path) -> None:
    """Verify SHAP LinearExplainer aligns exact column names and generates all 3 plots."""
    clean_df, _ = load_and_profile_adult_data(W4D6_DIR / "data" / "raw")
    X_train, X_test, y_train, y_test, _, _ = split_adult_data(clean_df)
    base = train_adult_income_classifier(X_train, y_train, X_test, y_test, random_state=42)

    shap_res = explain_adult_logistic_model(
        pipeline=base["pipeline"],
        X_train=X_train,
        X_test=X_test,
        y_test=y_test,
        plots_dir=tmp_path,
        sample_size=200,
        random_state=42,
    )
    assert shap_res["explainer_type"] == "shap.LinearExplainer"
    assert shap_res["shap_matrix_shape"] == [200, shap_res["feature_count"]]
    assert shap_res["feature_count"] == 105
    for plot_file in shap_res["plot_paths"].values():
        p = Path(plot_file)
        assert p.exists() and p.stat().st_size > 5000


def test_model_card_pdf_all_12_sections_and_disclosure(tmp_path: Path) -> None:
    """Verify generated W4D5 evaluation model card is 1 page, readable, and covers all 12 sections."""
    pdf_out = tmp_path / "model_card.pdf"
    res = generate_model_card_pdf(repo_root=REPO_ROOT, output_pdf=pdf_out)
    assert res["page_count"] == 1
    assert res["all_12_sections_present"] is True
    assert res["missing_sections"] == []
    assert res["explicit_no_demographic_disclosure"] is True

    persisted_validation = validate_model_card_pdf(W4D6_DIR / "reports" / "model_card.pdf")
    assert persisted_validation["page_count"] == 1
    assert len(REQUIRED_CARD_SECTIONS) == 12
    assert persisted_validation["all_12_sections_present"] is True


def test_india_bias_case_report_completeness(tmp_path: Path) -> None:
    """Verify Indian AI bias report cites verified primary URLs and distinguishes facts vs proposals."""
    out_md = tmp_path / "india_bias_case.md"
    res = write_india_bias_case(out_md)
    text = out_md.read_text(encoding="utf-8")
    assert 150 <= res["summary_word_count"] <= 260
    assert "https://www.niti.gov.in/sites/default/files/2022-11/Ai_for_All_2022_02112022_0.pdf" in text
    assert "https://scroll.in/magazine/1001836/" in text
    assert "Documented Fact" in text and "Proposed Technical" in text


def test_persisted_w4d6_summary_parity() -> None:
    """Verify persisted W4D6 artifacts, fairness CSV, and evidence plots exist cleanly."""
    summary_file = W4D6_DIR / "data" / "processed" / "w4d6_execution_summary.json"
    comp_csv = W4D6_DIR / "data" / "processed" / "fairness_comparison.csv"
    assert summary_file.exists() and comp_csv.exists()
    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    comp_df = pd.read_csv(comp_csv)
    assert len(comp_df) == 2
    assert summary["model_card_validation"]["all_12_sections_present"] is True
