"""Main execution entrypoint for W4D6 Responsible AI: Bias, Fairness & Transparency."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from .adult_income_pipeline import (
    load_and_profile_adult_data,
    split_adult_data,
    train_adult_income_classifier,
)
from .explainability import explain_adult_logistic_model
from .fairness_audit import run_fairness_audit_and_reweighing
from .india_bias_case import write_india_bias_case
from .model_card import generate_model_card_pdf


def _write_evidence_logs(
    evidence_dir: Path,
    profile: Dict[str, Any],
    split_info: Dict[str, Any],
    baseline_res: Dict[str, Any],
    fairness_res: Dict[str, Any],
    shap_res: Dict[str, Any],
    card_res: Dict[str, Any],
    india_res: Dict[str, Any],
) -> None:
    """Persist structured verification evidence logs from live pipeline outputs."""
    evidence_dir.mkdir(parents=True, exist_ok=True)

    # 01_dataset_and_execution.txt
    src_meta = profile.get("source_metadata", {})
    log01 = [
        "W4D6 DATASET ACQUISITION, CLEANING & PIPELINE EXECUTION",
        "=" * 64,
        f"Dataset Name: {profile['dataset_name']}",
        f"Source URL: {src_meta.get('source_url', 'local_csv')}",
        f"Dataset Page: {src_meta.get('dataset_page', 'UCI Archive #2')}",
        f"Citation: {src_meta.get('citation', 'Kohavi (1996)')}",
        f"License: {src_meta.get('license', 'CC BY 4.0')}",
        f"Download Timestamp (UTC): {src_meta.get('downloaded_utc', 'N/A')}",
        f"Raw Shape: {profile['raw_shape']}",
        f"Raw Missing ('?') Counts: {json.dumps(profile['raw_missing_question_mark_counts'])}",
        f"Exact Duplicate Rows Removed: {profile['exact_duplicates_removed']}",
        f"Cleaned Shape: {profile['cleaned_shape']}",
        f"Income Distribution: {json.dumps(profile['income_distribution'])}",
        f"Sex Distribution: {json.dumps(profile['sex_distribution'])}",
        f"Favorable Outcome: {profile['favorable_outcome']}",
        f"Unfavorable Outcome: {profile['unfavorable_outcome']}",
        f"Protected Attribute: {profile['protected_attribute']}",
        f"Stratified Split: {split_info['train_rows']} train / {split_info['test_rows']} test (test_size=0.2, random_state=42)",
        f"Baseline Test Metrics: {json.dumps(baseline_res['metrics'])}",
        f"Reweighed Test Metrics: {json.dumps(fairness_res['mitigated_metrics'])}",
    ]
    (evidence_dir / "01_dataset_and_execution.txt").write_text("\n".join(log01) + "\n", encoding="utf-8")

    # 02_fairness_metrics.txt
    gt_tr = fairness_res["ground_truth_train"]
    gt_te = fairness_res["ground_truth_test"]
    bf = fairness_res["baseline_fairness"]
    log02 = [
        "W4D6 AIF360 BASELINE FAIRNESS AUDIT (SEX PROTECTED ATTRIBUTE)",
        "=" * 64,
        "Privileged Group: sex_binary = 1 (Male) | Unprivileged Group: sex_binary = 0 (Female)",
        f"Ground-Truth Train Base Rates -> Male: {gt_tr['privileged_base_rate']}, Female: {gt_tr['unprivileged_base_rate']}",
        f"Ground-Truth Train Disparate Impact: {gt_tr['disparate_impact']} | Stat Parity Diff: {gt_tr['statistical_parity_difference']}",
        f"Ground-Truth Test  Disparate Impact: {gt_te['disparate_impact']} | Stat Parity Diff: {gt_te['statistical_parity_difference']}",
        "-" * 64,
        "Baseline LogisticRegression Untouched Test Fairness Metrics:",
        f"  Disparate Impact:              {bf['disparate_impact']:.4f}",
        f"  Statistical Parity Difference: {bf['statistical_parity_difference']:.4f}",
        f"  Equal Opportunity Difference:  {bf['equal_opportunity_difference']:.4f}",
        f"  Average Odds Difference:       {bf['average_odds_difference']:.4f}",
        f"  Selection Rate (Male vs Fem):  {bf['privileged_selection_rate']:.4f} vs {bf['unprivileged_selection_rate']:.4f}",
        f"  True Positive Rate (M vs F):   {bf['privileged_tpr']:.4f} vs {bf['unprivileged_tpr']:.4f}",
        f"80% Rule Note: {fairness_res['eighty_percent_heuristic_note']}",
    ]
    (evidence_dir / "02_fairness_metrics.txt").write_text("\n".join(log02) + "\n", encoding="utf-8")

    # 03_mitigation_results.txt
    mf = fairness_res["mitigated_fairness"]
    bm = fairness_res["baseline_metrics"]
    mm = fairness_res["mitigated_metrics"]
    log03 = [
        "W4D6 AIF360 REWEIGHING MITIGATION RESULTS (TRAIN-ONLY FIT)",
        "=" * 64,
        f"Training Sample Weight Stats: {json.dumps(fairness_res['sample_weight_stats'])}",
        f"Subgroup Reweighing Weights:  {json.dumps(fairness_res['reweighing_subgroup_weights'])}",
        "-" * 64,
        "BEFORE vs AFTER REWEIGHING (UNTOUCHED TEST SET):",
        f"  Accuracy:  {bm['accuracy']:.4f} -> {mm['accuracy']:.4f}",
        f"  Precision: {bm['precision']:.4f} -> {mm['precision']:.4f}",
        f"  Recall:    {bm['recall']:.4f} -> {mm['recall']:.4f}",
        f"  F1-Score:  {bm['f1']:.4f} -> {mm['f1']:.4f}",
        f"  ROC-AUC:   {bm['roc_auc']:.4f} -> {mm['roc_auc']:.4f}",
        f"  Disparate Impact:              {bf['disparate_impact']:.4f} -> {mf['disparate_impact']:.4f}",
        f"  Statistical Parity Difference: {bf['statistical_parity_difference']:.4f} -> {mf['statistical_parity_difference']:.4f}",
        f"  Equal Opportunity Difference:  {bf['equal_opportunity_difference']:.4f} -> {mf['equal_opportunity_difference']:.4f}",
        f"  Average Odds Difference:       {bf['average_odds_difference']:.4f} -> {mf['average_odds_difference']:.4f}",
        f"  Selection Rate (Male vs Fem):  {mf['privileged_selection_rate']:.4f} vs {mf['unprivileged_selection_rate']:.4f}",
    ]
    (evidence_dir / "03_mitigation_results.txt").write_text("\n".join(log03) + "\n", encoding="utf-8")

    # 04_shap_results.txt
    loc = shap_res["local_instance_summary"]
    log04 = [
        "W4D6 SHAP LINEAREXPLAINER AUDIT RESULTS",
        "=" * 64,
        f"Explainer: {shap_res['explainer_type']}",
        f"Evaluated Test Rows: {shap_res['evaluated_test_samples']} | Feature Count: {shap_res['feature_count']}",
        f"Base Value E[f(x)] (log-odds): {shap_res['expected_base_value_log_odds']:.4f}",
        f"Interpretation: {shap_res['interpretation_guide']}",
        "Top 10 Global Features (Mean |SHAP|):",
        *[
            f"  {i+1:2d}. {item['feature']}: mean|SHAP|={item['mean_abs_shap']:.4f}, coef={item['model_coefficient']:.4f}"
            for i, item in enumerate(shap_res["top_global_features"][:10])
        ],
        "-" * 64,
        f"Local Instance Test Row #{loc['test_row_index']}: True={loc['true_label']}, P(>50K)={loc['predicted_prob_gt50k']:.4f}, f(x)={loc['predicted_log_odds']:.4f}",
        f"  Top Positive Drivers: {json.dumps(loc['top_positive_drivers'])}",
        f"  Top Negative Drivers: {json.dumps(loc['top_negative_drivers'])}",
        f"Plots Saved: {json.dumps(shap_res['plot_paths'], indent=2)}",
    ]
    (evidence_dir / "04_shap_results.txt").write_text("\n".join(log04) + "\n", encoding="utf-8")

    # 05_model_card_validation.txt
    log05 = [
        "W4D6 MODEL CARD PDF & INDIA BIAS CASE VALIDATION",
        "=" * 64,
        f"Model Card PDF: {card_res['pdf_path']}",
        f"PDF Size (bytes): {card_res['size_bytes']} | Pages: {card_res['page_count']} | Extracted Chars: {card_res['extracted_char_count']}",
        f"All 12 Sections Present: {card_res['all_12_sections_present']}",
        f"Missing Sections: {card_res['missing_sections']}",
        f"Explicit Zero-Demographic Disclosure Found: {card_res['explicit_no_demographic_disclosure']}",
        "-" * 64,
        f"India Bias Case Report: {india_res['report_path']}",
        f"Summary Word Count: {india_res['summary_word_count']} | Verified Primary Sources: {india_res['verified_source_count']}",
    ]
    (evidence_dir / "05_model_card_validation.txt").write_text("\n".join(log05) + "\n", encoding="utf-8")


def run_w4d6_pipeline(base_dir: Path | None = None) -> Dict[str, Any]:
    """Execute the complete W4D6 Responsible AI pipeline and save all outputs."""
    w4d6_dir = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parents[1]
    repo_root = w4d6_dir.parents[1]

    raw_dir = w4d6_dir / "data" / "raw"
    processed_dir = w4d6_dir / "data" / "processed"
    models_dir = w4d6_dir / "models"
    reports_dir = w4d6_dir / "reports"
    evidence_dir = w4d6_dir / "evidence"
    plots_dir = evidence_dir / "plots"

    for folder in (processed_dir, models_dir, reports_dir, plots_dir):
        folder.mkdir(parents=True, exist_ok=True)

    clean_df, profile = load_and_profile_adult_data(raw_dir)
    clean_df.to_csv(processed_dir / "adult_cleaned.csv", index=False, encoding="utf-8")

    X_train, X_test, y_train, y_test, sex_train, sex_test = split_adult_data(clean_df)
    split_info = {"train_rows": int(len(X_train)), "test_rows": int(len(X_test)), "test_size": 0.2, "random_state": 42}

    baseline_res = train_adult_income_classifier(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        random_state=42,
        save_path=models_dir / "adult_baseline_logreg.pkl",
    )

    fairness_res = run_fairness_audit_and_reweighing(
        X_train=X_train,
        y_train=y_train,
        sex_train=sex_train,
        X_test=X_test,
        y_test=y_test,
        sex_test=sex_test,
        baseline_result=baseline_res,
        models_dir=models_dir,
        plots_dir=plots_dir,
        random_state=42,
    )

    shap_res = explain_adult_logistic_model(
        pipeline=baseline_res["pipeline"],
        X_train=X_train,
        X_test=X_test,
        y_test=y_test,
        plots_dir=plots_dir,
        sample_size=1000,
        random_state=42,
    )

    card_res = generate_model_card_pdf(repo_root=repo_root, output_pdf=reports_dir / "model_card.pdf")
    india_res = write_india_bias_case(output_md=reports_dir / "india_bias_case.md")

    fairness_res["comparison_df"].to_csv(processed_dir / "fairness_comparison.csv", index=False, encoding="utf-8")
    (processed_dir / "dataset_summary.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")
    (processed_dir / "shap_summary.json").write_text(json.dumps(shap_res, indent=2), encoding="utf-8")

    summary_payload = {
        "dataset_profile": profile,
        "split": split_info,
        "fairness_audit": {
            k: v for k, v in fairness_res.items() if k not in ("comparison_df", "mitigated_pipeline")
        },
        "shap_summary": shap_res,
        "model_card_validation": card_res,
        "india_bias_case": india_res,
    }
    (processed_dir / "w4d6_execution_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    _write_evidence_logs(
        evidence_dir=evidence_dir,
        profile=profile,
        split_info=split_info,
        baseline_res=baseline_res,
        fairness_res=fairness_res,
        shap_res=shap_res,
        card_res=card_res,
        india_res=india_res,
    )

    return summary_payload


def main() -> None:
    """CLI entrypoint printing concise W4D6 completion summary."""
    res = run_w4d6_pipeline()
    fa = res["fairness_audit"]
    bm = fa["baseline_metrics"]
    mm = fa["mitigated_metrics"]
    bf = fa["baseline_fairness"]
    mf = fa["mitigated_fairness"]
    print("W4D6 Responsible AI Pipeline Completed Successfully.")
    print(f"Adult Income Cleaned Rows: {res['dataset_profile']['cleaned_shape'][0]}")
    print(
        f"Baseline LR -> Acc={bm['accuracy']:.4f}, F1={bm['f1']:.4f}, AUC={bm['roc_auc']:.4f}, "
        f"DI={bf['disparate_impact']:.4f}, SPD={bf['statistical_parity_difference']:.4f}, "
        f"EOD={bf['equal_opportunity_difference']:.4f}, AOD={bf['average_odds_difference']:.4f}"
    )
    print(
        f"Reweighed LR -> Acc={mm['accuracy']:.4f}, F1={mm['f1']:.4f}, AUC={mm['roc_auc']:.4f}, "
        f"DI={mf['disparate_impact']:.4f}, SPD={mf['statistical_parity_difference']:.4f}, "
        f"EOD={mf['equal_opportunity_difference']:.4f}, AOD={mf['average_odds_difference']:.4f}"
    )
    print(
        f"SHAP Features={res['shap_summary']['feature_count']}, Base Log-Odds={res['shap_summary']['expected_base_value_log_odds']:.4f}"
    )
    print(
        f"Model Card PDF Pages={res['model_card_validation']['page_count']}, "
        f"12 Sections OK={res['model_card_validation']['all_12_sections_present']}"
    )
    print(f"India Bias Case Summary Words={res['india_bias_case']['summary_word_count']}")


if __name__ == "__main__":
    main()
