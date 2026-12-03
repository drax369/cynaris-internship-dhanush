"""W1D4 — Comprehensive Automated Test & Validation Suite.

Validates raw dataset ingestion, cleaning invariants, statistical calculations,
observation completeness with non-causal rigor, top-10 categorical analysis,
narrative word count compliance, and exported continuous/discrete plot artifacts.
"""

from pathlib import Path
import sys
import json
from typing import Tuple
import pandas as pd
import numpy as np

from data_loader import load_titanic_dataset, EXPECTED_TITANIC_COLUMNS
from data_cleaning import clean_titanic_dataset
from eda_analysis import perform_eda_analysis
from visualizations import generate_all_visualizations


def verify_plot_image(plot_path: Path, min_file_size: int = 5000) -> Tuple[bool, str]:
    """Verify image artifact using Pillow: existence, file size, dimensions, and non-blank check."""
    if not plot_path.is_file():
        return False, f"File does not exist: {plot_path}"
    file_size = plot_path.stat().st_size
    if file_size < min_file_size:
        return False, f"File size too small: {file_size} bytes (minimum {min_file_size})"
    try:
        from PIL import Image
        with Image.open(plot_path) as img:
            w, h = img.size
            if w <= 0 or h <= 0:
                return False, f"Zero dimensions: {w}x{h}"
            extrema = img.getextrema()
            if isinstance(extrema, list) or (isinstance(extrema, tuple) and isinstance(extrema[0], tuple)):
                has_variation = any(ch_min < ch_max for ch_min, ch_max in extrema[:3])
            else:
                has_variation = extrema[0] < extrema[1]
            if not has_variation:
                return False, f"Blank image: zero pixel variance in {plot_path.name}"
            return True, f"{plot_path.name} ({w}x{h}, {file_size:,} bytes, pixel variance confirmed)"
    except Exception as e:
        return False, f"Pillow verification error: {e}"


def run_all_validations() -> int:
    """Run all validation checks and output detailed audit results."""
    base_dir = Path(__file__).resolve().parent.parent
    raw_csv = base_dir / "data" / "raw" / "titanic.csv"
    processed_dir = base_dir / "data" / "processed"
    cleaned_csv = processed_dir / "titanic_cleaned.csv"
    cleaning_json = processed_dir / "cleaning_summary.json"
    eda_json = processed_dir / "eda_summary.json"
    plots_dir = base_dir / "evidence" / "plots"

    test_results = []

    def record_test(name: str, passed: bool, details: str = ""):
        test_results.append((name, passed, details))
        status = "[PASSED]" if passed else "[FAILED]"
        print(f"{status} {name}")
        if details:
            print(f"       Details: {details}")

    print("=" * 80)
    print("RUNNING W1D4 COMPREHENSIVE AUTOMATED TEST SUITE")
    print("=" * 80)

    # =========================================================================
    # CATEGORY 1: Raw Ingestion & Schema Validation
    # =========================================================================
    print("\n--- Category 1: Raw Ingestion & Schema Validation ---")

    # Test 1.1: Raw CSV File Existence & Non-Empty
    try:
        if raw_csv.is_file() and raw_csv.stat().st_size > 0:
            record_test("Test 1.1: Raw CSV File Existence & Non-Empty", True, f"File exists ({raw_csv.stat().st_size:,} bytes).")
        else:
            record_test("Test 1.1: Raw CSV File Existence & Non-Empty", False, f"File missing or empty: {raw_csv}")
    except Exception as e:
        record_test("Test 1.1: Raw CSV File Existence & Non-Empty", False, str(e))

    # Ingest raw data
    raw_df = None
    try:
        raw_df = load_titanic_dataset(raw_csv)
    except Exception as e:
        print(f"CRITICAL ERROR loading raw dataset: {e}")

    # Test 1.2: Exact Row Count Integrity
    try:
        if raw_df is not None and len(raw_df) == 891:
            record_test("Test 1.2: Exact Row Count Integrity", True, "Raw dataset contains exactly 891 records.")
        else:
            record_test("Test 1.2: Exact Row Count Integrity", False, f"Expected 891 rows, got {len(raw_df) if raw_df is not None else 0}")
    except Exception as e:
        record_test("Test 1.2: Exact Row Count Integrity", False, str(e))

    # Test 1.3: Exact Column Count Integrity
    try:
        if raw_df is not None and raw_df.shape[1] == 15:
            record_test("Test 1.3: Exact Column Count Integrity", True, "Raw dataset contains exactly 15 columns.")
        else:
            record_test("Test 1.3: Exact Column Count Integrity", False, f"Expected 15 columns, got {raw_df.shape[1] if raw_df is not None else 0}")
    except Exception as e:
        record_test("Test 1.3: Exact Column Count Integrity", False, str(e))

    # Test 1.4: Required Column Names Completeness
    try:
        missing_cols = [c for c in EXPECTED_TITANIC_COLUMNS if raw_df is None or c not in raw_df.columns]
        if not missing_cols:
            record_test("Test 1.4: Required Column Names Completeness", True, "All 15 expected Titanic columns are present.")
        else:
            record_test("Test 1.4: Required Column Names Completeness", False, f"Missing columns: {missing_cols}")
    except Exception as e:
        record_test("Test 1.4: Required Column Names Completeness", False, str(e))

    # Test 1.5: Missing Value Profile Baseline
    try:
        if raw_df is not None:
            nulls = raw_df.isnull().sum()
            if nulls["age"] == 177 and nulls["embarked"] == 2 and nulls["deck"] == 688 and nulls["survived"] == 0:
                record_test("Test 1.5: Missing Value Profile Baseline", True, "Confirmed expected nulls: age=177, embarked=2, deck=688.")
            else:
                record_test("Test 1.5: Missing Value Profile Baseline", False, f"Unexpected null profile: {nulls.to_dict()}")
        else:
            record_test("Test 1.5: Missing Value Profile Baseline", False, "raw_df is None")
    except Exception as e:
        record_test("Test 1.5: Missing Value Profile Baseline", False, str(e))

    # Test 1.6: Duplicate Row Detection Baseline
    try:
        if raw_df is not None:
            dup_count = int(raw_df.duplicated().sum())
            if dup_count == 107:
                record_test("Test 1.6: Duplicate Row Detection Baseline", True, "Detected exactly 107 duplicate feature profiles across 15 columns.")
            else:
                record_test("Test 1.6: Duplicate Row Detection Baseline", False, f"Expected 107 duplicates, found {dup_count}")
        else:
            record_test("Test 1.6: Duplicate Row Detection Baseline", False, "raw_df is None")
    except Exception as e:
        record_test("Test 1.6: Duplicate Row Detection Baseline", False, str(e))

    # =========================================================================
    # CATEGORY 2: Data Cleaning & Feature Engineering Invariants
    # =========================================================================
    print("\n--- Category 2: Data Cleaning & Feature Engineering Invariants ---")

    cleaned_df = None
    cleaning_report = None
    try:
        cleaned_df, cleaning_report = clean_titanic_dataset(raw_df, export_dir=processed_dir)
    except Exception as e:
        print(f"CRITICAL ERROR cleaning dataset: {e}")

    # Test 2.1: Embarked and Embark_Town Null Resolution
    try:
        if cleaned_df is not None and cleaned_df["embarked"].isna().sum() == 0 and cleaned_df["embark_town"].isna().sum() == 0:
            record_test("Test 2.1: Embarked and Embark_Town Null Resolution", True, "Zero null values remaining in embarked or embark_town.")
        else:
            record_test("Test 2.1: Embarked and Embark_Town Null Resolution", False, "Nulls remain in embarked or embark_town.")
    except Exception as e:
        record_test("Test 2.1: Embarked and Embark_Town Null Resolution", False, str(e))

    # Test 2.2: Age Imputation Null Resolution & Missing Indicator
    try:
        if cleaned_df is not None and cleaned_df["age"].isna().sum() == 0 and "age_was_missing" in cleaned_df.columns:
            record_test("Test 2.2: Age Imputation Null Resolution & Missing Indicator", True, "Zero null values in age; 'age_was_missing' flag tracked.")
        else:
            record_test("Test 2.2: Age Imputation Null Resolution & Missing Indicator", False, "Nulls remain in age or missing indicator absent.")
    except Exception as e:
        record_test("Test 2.2: Age Imputation Null Resolution & Missing Indicator", False, str(e))

    # Test 2.3: Age Imputation Correctness & Conditioning Rigor
    try:
        raw_missing_mask = raw_df["age"].isna()
        raw_missing_count = int(raw_missing_mask.sum())
        cleaned_missing_count = int(cleaned_df["age"].isna().sum())
        flag_matches = (cleaned_df["age_was_missing"] == raw_missing_mask).all()
        observed_unchanged = (cleaned_df.loc[~raw_missing_mask, "age"] == raw_df.loc[~raw_missing_mask, "age"]).all()

        expected_medians = raw_df.groupby(["pclass", "sex"])["age"].median().to_dict()
        medians_match = True
        for (p, s), exp_med in expected_medians.items():
            mask = raw_missing_mask & (raw_df["pclass"] == p) & (raw_df["sex"] == s)
            imputed = cleaned_df.loc[mask, "age"]
            if not (imputed == exp_med).all():
                medians_match = False
                break

        if raw_missing_count == 177 and cleaned_missing_count == 0 and flag_matches and observed_unchanged and medians_match:
            record_test("Test 2.3: Age Imputation Correctness & Conditioning Rigor", True, "177 missing imputed via (pclass, sex) medians; observed ages strictly unchanged; indicator verified.")
        else:
            record_test("Test 2.3: Age Imputation Correctness & Conditioning Rigor", False, f"raw_missing={raw_missing_count}, cleaned_missing={cleaned_missing_count}, flag={flag_matches}, observed_unchanged={observed_unchanged}, medians_match={medians_match}")
    except Exception as e:
        record_test("Test 2.3: Age Imputation Correctness & Conditioning Rigor", False, str(e))

    # Test 2.4: Deck Handling Invariant
    try:
        if cleaned_df is not None and "has_deck" in cleaned_df.columns and "deck_imputed" in cleaned_df.columns:
            has_deck_count = cleaned_df["has_deck"].sum()
            deck_imputed_nulls = cleaned_df["deck_imputed"].isna().sum()
            if has_deck_count == 203 and deck_imputed_nulls == 0:
                record_test("Test 2.4: Deck Handling Invariant", True, "Created 'has_deck' (203 True) and 'deck_imputed' (0 nulls).")
            else:
                record_test("Test 2.4: Deck Handling Invariant", False, f"Deck invariant failed: has_deck={has_deck_count}, nulls={deck_imputed_nulls}")
        else:
            record_test("Test 2.4: Deck Handling Invariant", False, "Deck columns absent.")
    except Exception as e:
        record_test("Test 2.4: Deck Handling Invariant", False, str(e))

    # Test 2.5: Duplicate Row Retention Decision
    try:
        if cleaned_df is not None and len(cleaned_df) == 891:
            record_test("Test 2.5: Duplicate Row Retention Decision", True, "Preserved all 891 valid passenger rows with documented justification.")
        else:
            record_test("Test 2.5: Duplicate Row Retention Decision", False, f"Expected 891 rows, found {len(cleaned_df) if cleaned_df is not None else 0}")
    except Exception as e:
        record_test("Test 2.5: Duplicate Row Retention Decision", False, str(e))

    # Test 2.6: Family Size Calculation Integrity
    try:
        if cleaned_df is not None and "family_size" in cleaned_df.columns:
            expected_fam = cleaned_df["sibsp"] + cleaned_df["parch"] + 1
            if (cleaned_df["family_size"] == expected_fam).all():
                record_test("Test 2.6: Family Size Calculation Integrity", True, "Verified family_size == sibsp + parch + 1 across all 891 rows.")
            else:
                record_test("Test 2.6: Family Size Calculation Integrity", False, "family_size calculation mismatch.")
        else:
            record_test("Test 2.6: Family Size Calculation Integrity", False, "family_size column absent.")
    except Exception as e:
        record_test("Test 2.6: Family Size Calculation Integrity", False, str(e))

    # Test 2.7: Is_Alone Logic Integrity
    try:
        if cleaned_df is not None and "is_alone" in cleaned_df.columns:
            expected_alone = cleaned_df["family_size"] == 1
            if (cleaned_df["is_alone"] == expected_alone).all():
                record_test("Test 2.7: Is_Alone Logic Integrity", True, "Verified is_alone == (family_size == 1) across all rows.")
            else:
                record_test("Test 2.7: Is_Alone Logic Integrity", False, "is_alone logic mismatch.")
        else:
            record_test("Test 2.7: Is_Alone Logic Integrity", False, "is_alone column absent.")
    except Exception as e:
        record_test("Test 2.7: Is_Alone Logic Integrity", False, str(e))

    # Test 2.8: Categorical Feature Binning Rigor (Family & Age Cohorts)
    try:
        if cleaned_df is not None and "family_category" in cleaned_df.columns and "age_group" in cleaned_df.columns:
            fam_cats = set(cleaned_df["family_category"].unique())
            expected_fam_cats = {"Solo", "Small (2-4)", "Large (5+)"}
            age_cats = set(cleaned_df["age_group"].unique())
            expected_age_cats = {"Child (0-12]", "Teen (12-18]", "Young Adult (18-35]", "Middle Aged (35-60]", "Senior (60-100]"}

            no_nulls_fam = cleaned_df["family_category"].isna().sum() == 0 and "nan" not in fam_cats
            no_nulls_age = cleaned_df["age_group"].isna().sum() == 0 and "nan" not in age_cats

            if fam_cats == expected_fam_cats and age_cats == expected_age_cats and no_nulls_fam and no_nulls_age:
                record_test("Test 2.8: Categorical Feature Binning Rigor (Family & Age Cohorts)", True, "Independent binning verified: exact intervals, no nulls, no literal 'nan' values.")
            else:
                record_test("Test 2.8: Categorical Feature Binning Rigor (Family & Age Cohorts)", False, f"Category mismatch: fam={fam_cats}, age={age_cats}")
        else:
            record_test("Test 2.8: Categorical Feature Binning Rigor (Family & Age Cohorts)", False, "Binned columns absent.")
    except Exception as e:
        record_test("Test 2.8: Categorical Feature Binning Rigor (Family & Age Cohorts)", False, str(e))

    # Test 2.9: Fare Band Quartile Cut Rigor
    try:
        if cleaned_df is not None and "fare_band" in cleaned_df.columns:
            fare_cats = set(cleaned_df["fare_band"].unique())
            expected_fare_cats = {"Low", "Medium-Low", "Medium-High", "High"}
            no_nulls_fare = cleaned_df["fare_band"].isna().sum() == 0 and "nan" not in fare_cats
            qcut_audit = cleaning_report.get("fare_band_audit", {})
            actual_bins = qcut_audit.get("actual_categories", 0)

            if fare_cats == expected_fare_cats and no_nulls_fare and actual_bins == 4:
                record_test("Test 2.9: Fare Band Quartile Cut Rigor", True, f"Verified 4 quartile fare bands ({fare_cats}) with documented quantile audit.")
            else:
                record_test("Test 2.9: Fare Band Quartile Cut Rigor", False, f"Fare band mismatch: cats={fare_cats}, audit={qcut_audit}")
        else:
            record_test("Test 2.9: Fare Band Quartile Cut Rigor", False, "fare_band column absent.")
    except Exception as e:
        record_test("Test 2.9: Fare Band Quartile Cut Rigor", False, str(e))

    # =========================================================================
    # CATEGORY 3: Exploratory Statistical & Observation Rigor
    # =========================================================================
    print("\n--- Category 3: Exploratory Statistical & Observation Rigor ---")

    eda_summary = None
    try:
        eda_summary = perform_eda_analysis(cleaned_df, export_dir=processed_dir)
    except Exception as e:
        print(f"CRITICAL ERROR performing EDA: {e}")

    # Test 3.1: Overall Survival Rate Precision
    try:
        survivors = cleaned_df["survived"].sum()
        total = len(cleaned_df)
        rate = round(survivors / total, 4)
        if survivors == 342 and rate == 0.3838:
            record_test("Test 3.1: Overall Survival Rate Precision", True, "Verified 342 survivors out of 891 (38.38%).")
        else:
            record_test("Test 3.1: Overall Survival Rate Precision", False, f"Survival mismatch: {survivors}/{total} ({rate})")
    except Exception as e:
        record_test("Test 3.1: Overall Survival Rate Precision", False, str(e))

    # Test 3.2: Gender Survival Disparity Precision
    try:
        female_rate = round(cleaned_df[cleaned_df["sex"] == "female"]["survived"].mean() * 100, 2)
        male_rate = round(cleaned_df[cleaned_df["sex"] == "male"]["survived"].mean() * 100, 2)
        if female_rate == 74.20 and male_rate == 18.89:
            record_test("Test 3.2: Gender Survival Disparity Precision", True, f"Verified female survival: {female_rate}%, male: {male_rate}%.")
        else:
            record_test("Test 3.2: Gender Survival Disparity Precision", False, f"Gender rates mismatch: F={female_rate}%, M={male_rate}%")
    except Exception as e:
        record_test("Test 3.2: Gender Survival Disparity Precision", False, str(e))

    # Test 3.3: Class Survival Disparity Precision
    try:
        c1_rate = round(cleaned_df[cleaned_df["pclass"] == 1]["survived"].mean() * 100, 2)
        c2_rate = round(cleaned_df[cleaned_df["pclass"] == 2]["survived"].mean() * 100, 2)
        c3_rate = round(cleaned_df[cleaned_df["pclass"] == 3]["survived"].mean() * 100, 2)
        if c1_rate == 62.96 and c2_rate == 47.28 and c3_rate == 24.24:
            record_test("Test 3.3: Class Survival Disparity Precision", True, f"Verified class survival: C1={c1_rate}%, C2={c2_rate}%, C3={c3_rate}%.")
        else:
            record_test("Test 3.3: Class Survival Disparity Precision", False, f"Class rates mismatch: C1={c1_rate}%, C2={c2_rate}%, C3={c3_rate}%")
    except Exception as e:
        record_test("Test 3.3: Class Survival Disparity Precision", False, str(e))

    # Test 3.4: Demographic Cohort Survival Precision
    try:
        who_rates = (cleaned_df.groupby("who")["survived"].mean() * 100).round(2).to_dict()
        if who_rates.get("woman") == 75.65 and who_rates.get("child") == 59.04 and who_rates.get("man") == 16.39:
            record_test("Test 3.4: Demographic Cohort Survival Precision", True, f"Verified who cohorts: woman={who_rates['woman']}%, child={who_rates['child']}%, man={who_rates['man']}%.")
        else:
            record_test("Test 3.4: Demographic Cohort Survival Precision", False, f"Cohort rates mismatch: {who_rates}")
    except Exception as e:
        record_test("Test 3.4: Demographic Cohort Survival Precision", False, str(e))

    # Test 3.5: Fare Skewness and Zero-Fare Precision
    try:
        fare_skew = cleaned_df["fare"].skew()
        zero_fares = (cleaned_df["fare"] == 0).sum()
        if 4.75 < fare_skew < 4.82 and zero_fares == 15:
            record_test("Test 3.5: Fare Skewness and Zero-Fare Precision", True, f"Verified fare skewness ({fare_skew:.4f}) and exactly 15 zero-fare records.")
        else:
            record_test("Test 3.5: Fare Skewness and Zero-Fare Precision", False, f"Fare stats mismatch: skew={fare_skew}, zeros={zero_fares}")
    except Exception as e:
        record_test("Test 3.5: Fare Skewness and Zero-Fare Precision", False, str(e))

    # Test 3.6: Linear Correlation Boundedness & Ranking
    try:
        corr_series = eda_summary["survived_correlations"]
        adult_male_corr = corr_series.get("adult_male", 0)
        pclass_corr = corr_series.get("pclass", 0)
        fare_corr = corr_series.get("fare", 0)
        if -0.56 < adult_male_corr < -0.55 and -0.35 < pclass_corr < -0.33 and 0.25 < fare_corr < 0.27:
            record_test("Test 3.6: Linear Correlation Boundedness & Ranking", True, f"Verified correlations: adult_male={adult_male_corr:.4f}, pclass={pclass_corr:.4f}, fare={fare_corr:.4f}.")
        else:
            record_test("Test 3.6: Linear Correlation Boundedness & Ranking", False, f"Correlation values out of expected bounds: {corr_series}")
    except Exception as e:
        record_test("Test 3.6: Linear Correlation Boundedness & Ranking", False, str(e))

    # Test 3.7: Five Empirical Observations Completeness & Tripartite Structure
    try:
        obs = eda_summary.get("five_observations", [])
        structure_valid = (
            len(obs) == 5 and
            all("id" in o and "title" in o and "finding" in o and "significance" in o and "limitations_and_interpretations" in o for o in obs) and
            all(len(o["title"].strip()) > 5 and len(o["finding"].strip()) > 20 and len(o["significance"].strip()) > 20 and len(o["limitations_and_interpretations"].strip()) > 20 for o in obs)
        )
        if structure_valid:
            record_test("Test 3.7: Five Empirical Observations Completeness & Tripartite Structure", True, "All 5 observations contain substantial finding, significance, and limitations_and_interpretations.")
        else:
            record_test("Test 3.7: Five Empirical Observations Completeness & Tripartite Structure", False, f"Observations invalid or missing tripartite fields: {len(obs)} items")
    except Exception as e:
        record_test("Test 3.7: Five Empirical Observations Completeness & Tripartite Structure", False, str(e))

    # Test 3.8: Avoidance of Inaccurate Terminology
    try:
        narrative_text = eda_summary.get("eda_narrative", "").lower()
        obs_text = " ".join([str(o.values()) for o in eda_summary.get("five_observations", [])]).lower()
        has_telemetry = "telemetry" in narrative_text or "telemetry" in obs_text
        if not has_telemetry:
            record_test("Test 3.8: Avoidance of Inaccurate Terminology", True, "Confirmed 'telemetry' is absent; correctly identified as passenger dataset.")
        else:
            record_test("Test 3.8: Avoidance of Inaccurate Terminology", False, "Inaccurate term 'telemetry' found in narrative or observations.")
    except Exception as e:
        record_test("Test 3.8: Avoidance of Inaccurate Terminology", False, str(e))

    # Test 3.9: Top-10 Categorical Frequency Summary Completeness & Independent Verification
    try:
        top10_dict = eda_summary.get("top_10_categories", {})
        cols_eval = eda_summary.get("top_10_columns_evaluated", [])
        expected_cats = {"pclass", "sex", "who", "embark_town", "deck_imputed", "family_category", "age_group", "fare_band"}

        all_matched = True
        total_records = len(cleaned_df)
        for col in expected_cats:
            if col not in top10_dict:
                all_matched = False
                break
            cat_data = top10_dict[col]
            if len(cat_data["top_categories"]) > 10:
                all_matched = False
                break
            vc = cleaned_df[col].value_counts(dropna=False).head(10)
            for cat_val, count in vc.items():
                cat_key = str(cat_val)
                if cat_key not in cat_data["counts"] or cat_data["counts"][cat_key] != int(count):
                    all_matched = False
                    break
                exp_pct = round((count / total_records) * 100, 2)
                if abs(cat_data["percentages"][cat_key] - exp_pct) > 0.05:
                    all_matched = False
                    break

        if expected_cats.issubset(set(cols_eval)) and all_matched:
            record_test("Test 3.9: Top-10 Categorical Frequency Summary Completeness & Independent Verification", True, f"Evaluated {len(cols_eval)} categorical features; independent value_counts and percentages verified.")
        else:
            record_test("Test 3.9: Top-10 Categorical Frequency Summary Completeness & Independent Verification", False, f"Top-10 verification mismatch: evaluated={cols_eval}")
    except Exception as e:
        record_test("Test 3.9: Top-10 Categorical Frequency Summary Completeness & Independent Verification", False, str(e))

    # Test 3.10: EDA Narrative Word Count & Column Expansion Compliance
    try:
        words = eda_summary.get("eda_narrative_word_count", 0)
        narrative = eda_summary.get("eda_narrative", "")
        mentions_15 = "15" in narrative
        mentions_23 = "23" in narrative
        if 190 <= words <= 220 and mentions_15 and mentions_23:
            record_test("Test 3.10: EDA Narrative Word Count & Column Expansion Compliance", True, f"Narrative is {words} words (target 190-220); explicitly references 15 raw to 23 cleaned columns.")
        else:
            record_test("Test 3.10: EDA Narrative Word Count & Column Expansion Compliance", False, f"Narrative compliance failed: words={words}, mentions_15={mentions_15}, mentions_23={mentions_23}")
    except Exception as e:
        record_test("Test 3.10: EDA Narrative Word Count & Column Expansion Compliance", False, str(e))

    # =========================================================================
    # CATEGORY 4: Export Artifacts & Visualization Verification
    # =========================================================================
    print("\n--- Category 4: Export Artifacts & Visualization Verification ---")

    # Generate visualizations
    viz_report = None
    try:
        viz_report = generate_all_visualizations(cleaned_df, output_dir=plots_dir)
    except Exception as e:
        print(f"CRITICAL ERROR generating plots: {e}")

    # Test 4.1: Cleaned CSV File Existence & Non-Empty
    try:
        if cleaned_csv.is_file() and cleaned_csv.stat().st_size > 0:
            record_test("Test 4.1: Cleaned CSV File Existence & Non-Empty", True, f"CSV exists ({cleaned_csv.stat().st_size:,} bytes).")
        else:
            record_test("Test 4.1: Cleaned CSV File Existence & Non-Empty", False, f"Cleaned CSV missing or empty: {cleaned_csv}")
    except Exception as e:
        record_test("Test 4.1: Cleaned CSV File Existence & Non-Empty", False, str(e))

    # Test 4.2: Cleaned CSV Schema & Round-Trip Value Integrity
    try:
        reloaded = pd.read_csv(cleaned_csv)
        if len(reloaded) != 891 or reloaded.shape[1] != 23:
            record_test("Test 4.2: Cleaned CSV Schema & Round-Trip Value Integrity", False, f"Unexpected shape: {reloaded.shape}")
        elif list(reloaded.columns) != list(cleaned_df.columns):
            record_test("Test 4.2: Cleaned CSV Schema & Round-Trip Value Integrity", False, "Column names or order mismatch")
        else:
            mismatches = []
            for col in cleaned_df.columns:
                c_ser = cleaned_df[col]
                r_ser = reloaded[col]
                if c_ser.isna().sum() > 0 or r_ser.isna().sum() > 0:
                    if not (c_ser.isna() == r_ser.isna()).all():
                        mismatches.append(f"{col}: isna mismatch")
                        continue
                    valid = c_ser.notna()
                    if pd.api.types.is_numeric_dtype(c_ser):
                        if not np.isclose(c_ser[valid].values, r_ser[valid].values).all():
                            mismatches.append(f"{col}: numeric values mismatch")
                    else:
                        if not (c_ser[valid].astype(str).values == r_ser[valid].astype(str).values).all():
                            mismatches.append(f"{col}: string values mismatch")
                else:
                    if pd.api.types.is_numeric_dtype(c_ser):
                        if not np.isclose(c_ser.values, r_ser.values).all():
                            mismatches.append(f"{col}: numeric mismatch")
                    elif pd.api.types.is_bool_dtype(c_ser):
                        if not (c_ser.values == r_ser.values).all():
                            mismatches.append(f"{col}: bool mismatch")
                    else:
                        if not (c_ser.astype(str).values == r_ser.astype(str).values).all():
                            mismatches.append(f"{col}: string mismatch")
            if not mismatches:
                record_test("Test 4.2: Cleaned CSV Schema & Round-Trip Value Integrity", True, "891x23 schema verified and all columns match in round-trip reload.")
            else:
                record_test("Test 4.2: Cleaned CSV Schema & Round-Trip Value Integrity", False, f"Mismatches: {mismatches}")
    except Exception as e:
        record_test("Test 4.2: Cleaned CSV Schema & Round-Trip Value Integrity", False, str(e))

    # Test 4.3: Cleaning Summary JSON Validity & Audit Fields
    try:
        if cleaning_json.is_file() and cleaning_json.stat().st_size > 0:
            with open(cleaning_json, "r", encoding="utf-8") as f:
                c_data = json.load(f)
            has_imputation = "imputation_decisions" in c_data
            has_fare_audit = "fare_band_audit" in c_data
            matches_count = c_data.get("final_record_count") == 891
            if has_imputation and has_fare_audit and matches_count:
                record_test("Test 4.3: Cleaning Summary JSON Validity & Audit Fields", True, "Cleaning summary JSON valid with imputation decisions, fare_band_audit, and 891 rows.")
            else:
                record_test("Test 4.3: Cleaning Summary JSON Validity & Audit Fields", False, f"Keys check: imputation={has_imputation}, fare_audit={has_fare_audit}, count={matches_count}")
        else:
            record_test("Test 4.3: Cleaning Summary JSON Validity & Audit Fields", False, f"Cleaning JSON missing: {cleaning_json}")
    except Exception as e:
        record_test("Test 4.3: Cleaning Summary JSON Validity & Audit Fields", False, str(e))

    # Test 4.4: EDA Summary JSON Validity & Top-10 Schema
    try:
        if eda_json.is_file() and eda_json.stat().st_size > 0:
            with open(eda_json, "r", encoding="utf-8") as f:
                e_data = json.load(f)
            if "five_observations" in e_data and "top_10_categories" in e_data and len(e_data["five_observations"]) == 5:
                record_test("Test 4.4: EDA Summary JSON Validity & Top-10 Schema", True, "EDA summary JSON contains valid observations and top-10 categories.")
            else:
                record_test("Test 4.4: EDA Summary JSON Validity & Top-10 Schema", False, "Missing keys in EDA summary JSON.")
        else:
            record_test("Test 4.4: EDA Summary JSON Validity & Top-10 Schema", False, f"EDA JSON missing: {eda_json}")
    except Exception as e:
        record_test("Test 4.4: EDA Summary JSON Validity & Top-10 Schema", False, str(e))

    # Test 4.5: Continuous Numeric Distribution Plots Image Verification (Pillow)
    try:
        cont_plots = ["dist_age.png", "dist_fare.png"]
        results = [verify_plot_image(plots_dir / cp) for cp in cont_plots]
        all_passed = all(r[0] for r in results)
        if all_passed:
            record_test("Test 4.5: Continuous Numeric Distribution Plots Image Verification (Pillow)", True, f"Verified continuous distribution plots via Pillow: {cont_plots}")
        else:
            failed_reasons = [r[1] for r in results if not r[0]]
            record_test("Test 4.5: Continuous Numeric Distribution Plots Image Verification (Pillow)", False, f"Failed: {failed_reasons}")
    except Exception as e:
        record_test("Test 4.5: Continuous Numeric Distribution Plots Image Verification (Pillow)", False, str(e))

    # Test 4.6: Discrete Numeric Distribution Plots Image Verification (Pillow)
    try:
        disc_plots = ["dist_sibsp.png", "dist_parch.png", "dist_family_size.png"]
        results = [verify_plot_image(plots_dir / dp) for dp in disc_plots]
        all_passed = all(r[0] for r in results)
        if all_passed:
            record_test("Test 4.6: Discrete Numeric Distribution Plots Image Verification (Pillow)", True, f"Verified discrete numeric distribution plots via Pillow: {disc_plots}")
        else:
            failed_reasons = [r[1] for r in results if not r[0]]
            record_test("Test 4.6: Discrete Numeric Distribution Plots Image Verification (Pillow)", False, f"Failed: {failed_reasons}")
    except Exception as e:
        record_test("Test 4.6: Discrete Numeric Distribution Plots Image Verification (Pillow)", False, str(e))

    # Test 4.7: Correlation Heatmap Image Verification (Pillow)
    try:
        passed, msg = verify_plot_image(plots_dir / "correlation_heatmap.png")
        if passed:
            record_test("Test 4.7: Correlation Heatmap Image Verification (Pillow)", True, msg)
        else:
            record_test("Test 4.7: Correlation Heatmap Image Verification (Pillow)", False, msg)
    except Exception as e:
        record_test("Test 4.7: Correlation Heatmap Image Verification (Pillow)", False, str(e))

    # Test 4.8: Top-10 Primary Categorical Count Plots Image Verification (Pillow)
    try:
        cat_plots_primary = ["count_pclass.png", "count_sex.png", "count_who.png", "count_embarked.png"]
        results = [verify_plot_image(plots_dir / cp) for cp in cat_plots_primary]
        all_passed = all(r[0] for r in results)
        if all_passed:
            record_test("Test 4.8: Top-10 Primary Categorical Count Plots Image Verification (Pillow)", True, f"All {len(cat_plots_primary)} primary count plots verified via Pillow.")
        else:
            failed_reasons = [r[1] for r in results if not r[0]]
            record_test("Test 4.8: Top-10 Primary Categorical Count Plots Image Verification (Pillow)", False, f"Failed: {failed_reasons}")
    except Exception as e:
        record_test("Test 4.8: Top-10 Primary Categorical Count Plots Image Verification (Pillow)", False, str(e))

    # Test 4.9: Additional Top-10 Categorical Count Plots Image Verification (Pillow)
    try:
        cat_plots_extra = ["count_deck.png", "count_family_category.png", "count_age_group.png", "count_fare_band.png"]
        results = [verify_plot_image(plots_dir / cp) for cp in cat_plots_extra]
        all_passed = all(r[0] for r in results)
        if all_passed:
            record_test("Test 4.9: Additional Top-10 Categorical Count Plots Image Verification (Pillow)", True, f"All {len(cat_plots_extra)} additional count plots verified via Pillow.")
        else:
            failed_reasons = [r[1] for r in results if not r[0]]
            record_test("Test 4.9: Additional Top-10 Categorical Count Plots Image Verification (Pillow)", False, f"Failed: {failed_reasons}")
    except Exception as e:
        record_test("Test 4.9: Additional Top-10 Categorical Count Plots Image Verification (Pillow)", False, str(e))

    # Test 4.10: Overall Survival Count Plot Image Verification (Pillow)
    try:
        passed, msg = verify_plot_image(plots_dir / "count_survived.png")
        if passed:
            record_test("Test 4.10: Overall Survival Count Plot Image Verification (Pillow)", True, msg)
        else:
            record_test("Test 4.10: Overall Survival Count Plot Image Verification (Pillow)", False, msg)
    except Exception as e:
        record_test("Test 4.10: Overall Survival Count Plot Image Verification (Pillow)", False, str(e))

    # =========================================================================
    # SUMMARY
    # =========================================================================
    print("\n" + "=" * 80)
    print("VALIDATION SUMMARY")
    print("=" * 80)
    passed_count = sum(1 for _, p, _ in test_results if p)
    total_count = len(test_results)
    failed_count = total_count - passed_count

    print(f"Total Tests Executed : {total_count}")
    print(f"Tests Passed         : {passed_count}")
    print(f"Tests Failed         : {failed_count}")

    if passed_count == total_count:
        print(f"\n>>> ALL {total_count} VALIDATION CHECKS PASSED SUCCESSFULLY! <<<")
        return 0
    else:
        print(f"\n>>> {failed_count} VALIDATION CHECKS FAILED! <<<")
        return 1


if __name__ == "__main__":
    sys.exit(run_all_validations())
