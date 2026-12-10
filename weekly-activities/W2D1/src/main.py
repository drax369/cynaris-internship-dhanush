"""W2D1 — Feature Engineering & Encoding End-to-End Pipeline Orchestrator.

Preferred execution command (from weekly-activities/W2D1/):
    python -m src.main
"""

import json
from pathlib import Path
import sys
from typing import Any, Dict, Optional
import pandas as pd

# Allow running cleanly whether invoked via `python -m src.main` or `python src/main.py`
_PACKAGE_ROOT = Path(__file__).resolve().parent.parent
if str(_PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PACKAGE_ROOT))

from src.data_loader import NUMERIC_PREDICTOR_COLUMNS, load_or_generate_raw_dataset
from src.data_validation import validate_pipeline_artifacts, validate_raw_dataset
from src.encoding import run_encoding_pipeline
from src.feature_selection import run_feature_selection
from src.pipeline_builder import build_sklearn_preprocessing_pipeline
from src.preprocessing import (
    engineer_deterministic_features,
    fit_apply_imputation_and_profiles,
    split_train_test,
)
from src.scaling import SCALING_COLUMNS, run_scaling_pipeline
from src.visualizations import generate_all_visualizations


def run_full_pipeline(base_dir: Optional[Path] = None) -> int:
    """Execute the complete W2D1 Feature Engineering & Encoding pipeline.

    Parameters
    ----------
    base_dir : Path, optional
        Root W2D1 directory. Defaults to parent of src/.

    Returns
    -------
    int
        0 on complete success, non-zero on error.
    """
    if base_dir is None:
        base_dir = Path(__file__).resolve().parent.parent
    base_dir = Path(base_dir).resolve()

    raw_path = base_dir / "data" / "raw" / "student_performance.csv"
    processed_dir = base_dir / "data" / "processed"
    plots_dir = base_dir / "evidence" / "plots"

    print("=" * 80)
    print("W2D1 — FEATURE ENGINEERING & ENCODING PIPELINE")
    print("=" * 80)

    # STEP 1: Load Raw Student Dataset
    print("\n[STEP 1] Loading/Generating Raw Student Performance Dataset...")
    try:
        raw_df, raw_profile = load_or_generate_raw_dataset(csv_path=raw_path)
    except Exception as exc:
        print(f"CRITICAL ERROR in Step 1 (Dataset Loading): {exc}")
        return 1

    print(f"  - CSV Path              : {raw_profile['csv_path']}")
    print(f"  - Shape                 : {raw_profile['total_rows']} rows x {raw_profile['total_columns']} columns")
    print(f"  - Missing Values        : study_hrs={raw_profile['missing_value_counts']['study_hrs']} (total={raw_profile['total_missing_values']})")
    print(f"  - Grade Distribution    : {raw_profile['grade_distribution']}")

    # STEP 2: Validate Raw Dataset & Schema
    print("\n[STEP 2] Validating Raw Dataset Schema & Domain Invariants...")
    try:
        raw_validation = validate_raw_dataset(raw_df)
    except Exception as exc:
        print(f"CRITICAL ERROR in Step 2 (Raw Validation): {exc}")
        return 1

    print(f"  - Validation Passed     : {raw_validation['valid']} (rows={raw_validation['rows']}, cols={raw_validation['columns']})")
    print(f"  - Verified Grade Labels : {raw_validation['grade_labels_verified']}")

    # STEP 3: Generate Engineered Input Features (Deterministic, Input-Only)
    print("\n[STEP 3] Engineering Input-Only Categorical & Missingness Features...")
    try:
        engineered_df = engineer_deterministic_features(raw_df)
    except Exception as exc:
        print(f"CRITICAL ERROR in Step 3 (Feature Engineering): {exc}")
        return 1

    print("  - Added Features        : assignment_band, age_group, study_hrs_was_missing")
    print(f"  - Assignment Band Counts: {engineered_df['assignment_band'].value_counts().to_dict()}")
    print(f"  - Age Group Counts      : {engineered_df['age_group'].value_counts().to_dict()}")

    # STEP 4: Split Training and Testing Data BEFORE Fitting Preprocessing
    print("\n[STEP 4] Splitting Train/Test Sets (80/20, random_state=42) Prior to Fitting...")
    try:
        X_train, X_test, y_train, y_test, grade_train, grade_test = split_train_test(
            engineered_df, test_size=0.2, random_state=42
        )
    except Exception as exc:
        print(f"CRITICAL ERROR in Step 4 (Train/Test Split): {exc}")
        return 1

    print(f"  - Train Split Shape     : X_train={X_train.shape}, y_train={y_train.shape}")
    print(f"  - Test Split Shape      : X_test={X_test.shape}, y_test={y_test.shape}")

    # STEP 5: Fit & Apply Missing-Value Imputation (Train-Only) and Profiles
    print("\n[STEP 5] Fitting Median Imputer on Training Set & Deriving Student Profiles...")
    try:
        X_train_clean, X_test_clean, _, imputation_report = fit_apply_imputation_and_profiles(
            X_train, X_test
        )
    except Exception as exc:
        print(f"CRITICAL ERROR in Step 5 (Imputation): {exc}")
        return 1

    print(f"  - Train Fitted Median   : {imputation_report['train_fitted_median']} hours")
    print(f"  - Missing Before -> After (Train): {imputation_report['train_missing_before']} -> {imputation_report['train_missing_after']}")
    print(f"  - Missing Before -> After (Test) : {imputation_report['test_missing_before']} -> {imputation_report['test_missing_after']}")
    print(f"  - Records Dropped       : {imputation_report['records_dropped']} (100% retention)")
    print(f"  - Train Profiles        : {imputation_report['train_profile_counts']}")

    # STEP 6: Categorical Encoding Demonstrations
    print("\n[STEP 6] Demonstrating LabelEncoder, OneHotEncoder & OrdinalEncoder...")
    encoding_json_path = processed_dir / "encoding_summary.json"
    try:
        enc_res = run_encoding_pipeline(
            X_train_clean,
            X_test_clean,
            grade_train,
            grade_test,
            export_path=encoding_json_path,
        )
    except Exception as exc:
        print(f"CRITICAL ERROR in Step 6 (Encoding): {exc}")
        return 1

    enc_sum = enc_res["summary"]
    print(f"  - LabelEncoder (grade)  : {enc_sum['label_encoder']['label_mapping']}")
    print(f"  - OneHotEncoder Columns : {enc_sum['onehot_encoder']['output_feature_names']}")
    print(f"  - Unseen Category Demo  : 'Unseen_Transfer_Student' -> {enc_sum['onehot_encoder']['unknown_category_demo']['transformed_vector']}")
    print(f"  - OrdinalEncoder Maps   : {enc_sum['ordinal_encoder']['category_mappings']}")

    # STEP 7: Numerical Feature Scaling Demonstrations
    print("\n[STEP 7] Applying StandardScaler, MinMaxScaler & RobustScaler (Train-Fitted)...")
    scaling_json_path = processed_dir / "scaling_summary.json"
    try:
        scale_res = run_scaling_pipeline(
            X_train_clean,
            X_test_clean,
            columns=SCALING_COLUMNS,
            export_path=scaling_json_path,
        )
    except Exception as exc:
        print(f"CRITICAL ERROR in Step 7 (Scaling): {exc}")
        return 1

    for sc_key in ["standard", "minmax", "robust"]:
        sc_rep = scale_res["summary"]["scalers"][sc_key]
        study_after = sc_rep["train_after_stats"]["study_hrs"]
        print(
            f"  - {sc_rep['scaler_name']:14} (study_hrs train): "
            f"mean={study_after['mean']:+.4f}, std={study_after['std']:.4f}, "
            f"median={study_after['median']:+.4f}, range=[{study_after['min']:.4f}, {study_after['max']:.4f}]"
        )

    # STEP 8: Feature Selection (SelectKBest k=5)
    print("\n[STEP 8] Executing SelectKBest (f_regression, k=5) on Candidate Matrix...")
    fs_json_path = processed_dir / "feature_selection_summary.json"
    try:
        fs_res = run_feature_selection(
            X_train_clean=X_train_clean,
            X_test_clean=X_test_clean,
            y_train=y_train,
            train_ohe_df=enc_res["train_ohe_df"],
            test_ohe_df=enc_res["test_ohe_df"],
            train_ord_df=enc_res["train_ord_df"],
            test_ord_df=enc_res["test_ord_df"],
            k=5,
            export_path=fs_json_path,
        )
    except Exception as exc:
        print(f"CRITICAL ERROR in Step 8 (SelectKBest): {exc}")
        return 1

    fs_sum = fs_res["summary"]
    print(f"  - Candidate Features    : {fs_sum['total_candidate_features']}")
    print(f"  - Target Leakage Audit  : {fs_sum['leakage_audit']}")
    print("  - Top-5 Selected Features:")
    for exp in fs_sum["selected_feature_explanations"]:
        print(
            f"      * #{exp['rank']} {exp['feature']:38}: "
            f"F={exp['f_score']:7.2f}, p={exp['p_value']:.2e}, r={exp['pearson_r_train']:+.4f}"
        )
    print(
        f"  - Max Selected Pair Corr: |r| = {fs_sum['max_abs_off_diagonal_correlation']:.4f} "
        f"({fs_sum['max_abs_correlation_pair']['feature_1']} vs {fs_sum['max_abs_correlation_pair']['feature_2']})"
    )

    # Fit & verify unified sklearn Pipeline + ColumnTransformer parity
    unified_pipe = build_sklearn_preprocessing_pipeline(k=5)
    X_train_raw_inputs = X_train[NUMERIC_PREDICTOR_COLUMNS]
    X_test_raw_inputs = X_test[NUMERIC_PREDICTOR_COLUMNS]
    X_tr_pipe = unified_pipe.fit_transform(X_train_raw_inputs, y_train)
    X_te_pipe = unified_pipe.transform(X_test_raw_inputs)
    pipe_selected = list(X_tr_pipe.columns)
    print(
        f"  - Unified sklearn Pipe  : train={X_tr_pipe.shape}, test={X_te_pipe.shape}, "
        f"selected_match={set(pipe_selected) == set(fs_sum['selected_features'])}"
    )

    # STEP 9: Generate Visualizations
    print("\n[STEP 9] Generating Publication-Quality Visualizations...")
    try:
        viz_report = generate_all_visualizations(
            train_orig=scale_res["train_original"],
            scaled_train=scale_res["scaled_train"],
            X_train_cand=fs_res["X_train_candidates"],
            y_train=y_train,
            fs_summary=fs_sum,
            scaling_cols=SCALING_COLUMNS,
            output_dir=plots_dir,
        )
    except Exception as exc:
        print(f"CRITICAL ERROR in Step 9 (Visualizations): {exc}")
        return 1

    print(f"  - Plots Output Dir      : {viz_report['output_directory']}")
    print(f"  - Total Plots Generated : {viz_report['total_plots_generated']}")
    for key, fname in viz_report["plots"].items():
        print(f"      * {key:32}: {fname}")

    # STEP 10: Export Processed Dataset & Pipeline Summary
    print("\n[STEP 10] Exporting Processed Dataset & Master Pipeline Summary...")
    processed_csv_path = processed_dir / "student_performance_processed.csv"
    pipeline_json_path = processed_dir / "pipeline_summary.json"
    try:
        train_export = X_train_clean.copy()
        train_export["split"] = "train"
        train_export["final_score"] = y_train
        train_export["grade"] = grade_train
        train_export["grade_encoded"] = enc_res["y_grade_train_enc"]
        for col in enc_res["train_ord_df"].columns:
            train_export[col] = enc_res["train_ord_df"][col]
        for col in enc_res["train_ohe_df"].columns:
            train_export[col] = enc_res["train_ohe_df"][col]

        test_export = X_test_clean.copy()
        test_export["split"] = "test"
        test_export["final_score"] = y_test
        test_export["grade"] = grade_test
        test_export["grade_encoded"] = enc_res["y_grade_test_enc"]
        for col in enc_res["test_ord_df"].columns:
            test_export[col] = enc_res["test_ord_df"][col]
        for col in enc_res["test_ohe_df"].columns:
            test_export[col] = enc_res["test_ohe_df"][col]

        processed_df = pd.concat([train_export, test_export], axis=0).sort_index()
        processed_dir.mkdir(parents=True, exist_ok=True)
        processed_df.to_csv(processed_csv_path, index=False)

        pipeline_summary: Dict[str, Any] = {
            "activity": "W2D1 — Feature Engineering & Encoding",
            "dataset_profile": raw_profile,
            "raw_validation": raw_validation,
            "split_summary": {
                "method": "train_test_split",
                "test_size": 0.2,
                "random_state": 42,
                "train_count": int(len(X_train_clean)),
                "test_count": int(len(X_test_clean)),
            },
            "imputation_summary": imputation_report,
            "processed_csv_path": str(processed_csv_path),
            "processed_shape": [int(processed_df.shape[0]), int(processed_df.shape[1])],
            "encoding_summary_path": str(encoding_json_path),
            "scaling_summary_path": str(scaling_json_path),
            "feature_selection_summary_path": str(fs_json_path),
            "unified_sklearn_pipeline": {
                "scaler": "StandardScaler",
                "k": 5,
                "train_output_shape": [int(X_tr_pipe.shape[0]), int(X_tr_pipe.shape[1])],
                "test_output_shape": [int(X_te_pipe.shape[0]), int(X_te_pipe.shape[1])],
                "selected_features": pipe_selected,
                "matches_imperative_selection": set(pipe_selected) == set(fs_sum["selected_features"]),
            },
            "visualization_report": viz_report,
        }
        with open(pipeline_json_path, "w", encoding="utf-8") as f:
            json.dump(pipeline_summary, f, indent=2)
    except Exception as exc:
        print(f"CRITICAL ERROR in Step 10 (Export): {exc}")
        return 1

    print(f"  - Processed CSV         : {processed_csv_path} ({processed_df.shape[0]}x{processed_df.shape[1]})")
    print(f"  - Pipeline Summary JSON : {pipeline_json_path}")

    # STEP 11: Final Validation Check on Exported Artifacts
    print("\n[STEP 11] Performing Final Automated Artifact Verification...")
    passed_count, failed_count, val_results = validate_pipeline_artifacts(base_dir=base_dir)
    for name, passed, detail in val_results:
        tag = "[PASSED]" if passed else "[FAILED]"
        print(f"  {tag} {name}: {detail}")

    # STEP 12: Summary
    print("\n" + "=" * 80)
    if failed_count == 0:
        print(f">>> W2D1 PIPELINE COMPLETED SUCCESSFULLY ({passed_count}/{passed_count + failed_count} artifact checks passed)! <<<")
        print("=" * 80)
        return 0

    print(f">>> W2D1 PIPELINE COMPLETED WITH VALIDATION FAILURES ({failed_count} failed)! <<<")
    print("=" * 80)
    return 1


if __name__ == "__main__":
    sys.exit(run_full_pipeline())
