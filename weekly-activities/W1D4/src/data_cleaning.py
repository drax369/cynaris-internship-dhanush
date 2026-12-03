"""W1D4 — Data Cleaning Module for Titanic Exploratory Data Analysis.

Performs audited missing value handling, feature engineering, and duplicate analysis
with justified decisions, preserving row integrity and exporting cleaned artifacts.
"""

from pathlib import Path
import json
from typing import Dict, Any, Tuple, Optional
import pandas as pd
import numpy as np


def clean_titanic_dataset(
    df: pd.DataFrame,
    export_dir: Optional[Path] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Clean and transform the Titanic passenger dataset with complete audit accounting.

    Parameters
    ----------
    df : pd.DataFrame
        Raw Titanic DataFrame.
    export_dir : Path, optional
        Directory where cleaned CSV and audit summary JSON should be exported.
        If None, resolves to 'data/processed' relative to this project.

    Returns
    -------
    Tuple[pd.DataFrame, Dict[str, Any]]
        Cleaned DataFrame and comprehensive cleaning audit report dictionary.
    """
    cleaned = df.copy(deep=True)
    initial_rows = len(cleaned)
    initial_cols = cleaned.shape[1]

    # 1. Audit initial missing values and duplicates
    initial_nulls = cleaned.isnull().sum().to_dict()
    initial_duplicates = int(cleaned.duplicated().sum())

    # 2. Duplicate Analysis Documentation:
    # 107 records share identical feature profiles across all 15 recorded columns.
    # Because the dataset excludes unique passenger identifiers (Name, PassengerId,
    # Ticket number), it cannot be determined with certainty whether these duplicate
    # profiles represent distinct passengers who shared identical demographic and
    # ticket characteristics, or duplicate recording entries. We retain all 891
    # records in the analysis to avoid arbitrary row removal and document this
    # limitation explicitly.
    duplicate_handling_decision = (
        "Retained all 107 duplicate feature profiles. Because unique identifiers "
        "(such as Name, PassengerId, or Ticket number) are omitted from this dataset, "
        "it cannot be established with certainty whether these rows represent distinct "
        "passengers sharing identical attributes or duplicate records. Rather than "
        "introducing arbitrary data exclusion, all 891 records are preserved and the "
        "limitation is documented."
    )

    # 3. Missing Value Imputation: Embarked and Embark_Town (2 rows missing)
    # Both missing records are imputed with the port of highest frequency ('S' / 'Southampton')
    embarked_mode = cleaned["embarked"].mode()[0]
    embark_town_mode = cleaned["embark_town"].mode()[0]
    cleaned["embarked"] = cleaned["embarked"].fillna(embarked_mode)
    cleaned["embark_town"] = cleaned["embark_town"].fillna(embark_town_mode)

    # 4. Missing Value Imputation: Age (177 rows missing, 19.87%)
    # Impute missing ages using median age conditioned on passenger class and sex.
    # This prevents distorting class- and gender-specific age profiles.
    cleaned["age_was_missing"] = cleaned["age"].isna()
    age_medians = cleaned.groupby(["pclass", "sex"])["age"].median().to_dict()

    for (pclass, sex), median_age in age_medians.items():
        mask = cleaned["age"].isna() & (cleaned["pclass"] == pclass) & (cleaned["sex"] == sex)
        cleaned.loc[mask, "age"] = median_age

    age_medians_serializable = {
        f"pclass_{p}_sex_{s}": float(val)
        for (p, s), val in age_medians.items()
    }

    # 5. Missing Value Handling: Deck (688 rows missing, 77.22%)
    # Excessive missingness means dropping rows would lose 77% of data, and imputing
    # specific letters would fabricate physical locations.
    # Create indicator 'has_deck' and impute 'deck_imputed' as 'Unknown'.
    cleaned["has_deck"] = cleaned["deck"].notna()
    cleaned["deck_imputed"] = cleaned["deck"].fillna("Unknown")

    # 6. Feature Engineering
    # - family_size: Total family members aboard (sibsp + parch + 1 for self)
    cleaned["family_size"] = cleaned["sibsp"] + cleaned["parch"] + 1

    # - is_alone: Boolean flag verifying companionship
    cleaned["is_alone"] = cleaned["family_size"] == 1

    # - family_category: Categorized family size for granular risk evaluation
    family_bins = [0, 1, 4, 20]
    family_labels = ["Solo", "Small (2-4)", "Large (5+)"]
    cleaned["family_category"] = pd.cut(
        cleaned["family_size"],
        bins=family_bins,
        labels=family_labels,
        right=True,
    ).astype(str)

    # - age_group: Life-stage demographic cohort with exact interval representation
    age_bins = [0, 12, 18, 35, 60, 100]
    age_labels = ["Child (0-12]", "Teen (12-18]", "Young Adult (18-35]", "Middle Aged (35-60]", "Senior (60-100]"]
    cleaned["age_group"] = pd.cut(
        cleaned["age"],
        bins=age_bins,
        labels=age_labels,
        right=True,
    ).astype(str)

    # - fare_band: Quartile-based fare categorization with duplicate quantile audit
    fare_band_series, fare_bins = pd.qcut(
        cleaned["fare"],
        q=4,
        labels=["Low", "Medium-Low", "Medium-High", "High"],
        duplicates="drop",
        retbins=True,
    )
    cleaned["fare_band"] = fare_band_series.astype(str)
    fare_bins_list = [float(b) for b in fare_bins]
    fare_band_unique_count = int(cleaned["fare_band"].nunique())

    final_rows = len(cleaned)
    final_cols = cleaned.shape[1]

    # Verify cleaning invariants
    if cleaned["age"].isna().sum() != 0:
        raise ValueError("Cleaning invariant violation: age still contains null values.")
    if cleaned["embarked"].isna().sum() != 0:
        raise ValueError("Cleaning invariant violation: embarked still contains null values.")
    if cleaned["embark_town"].isna().sum() != 0:
        raise ValueError("Cleaning invariant violation: embark_town still contains null values.")
    for binned_col in ["family_category", "age_group", "fare_band"]:
        if cleaned[binned_col].isna().sum() != 0 or (cleaned[binned_col] == "nan").any():
            raise ValueError(f"Cleaning invariant violation: {binned_col} contains null or literal 'nan' values.")
    if final_rows != initial_rows:
        raise ValueError(f"Cleaning invariant violation: row count changed from {initial_rows} to {final_rows}.")

    # 7. Build Audit Report
    cleaning_report = {
        "initial_record_count": initial_rows,
        "final_record_count": final_rows,
        "initial_column_count": initial_cols,
        "final_column_count": final_cols,
        "initial_missing_counts": initial_nulls,
        "final_missing_counts": cleaned.isnull().sum().to_dict(),
        "duplicate_rows_detected": initial_duplicates,
        "duplicate_handling_decision": duplicate_handling_decision,
        "imputation_decisions": {
            "embarked": f"Mode imputation ('{embarked_mode}') for 2 missing values.",
            "embark_town": f"Mode imputation ('{embark_town_mode}') for 2 missing values.",
            "age": "Median imputation grouped by (pclass, sex) for 177 missing values.",
            "age_medians_used": age_medians_serializable,
            "deck": "Retained original deck with 688 nulls; created 'has_deck' flag and 'deck_imputed' ('Unknown').",
        },
        "fare_band_audit": {
            "requested_quantiles": 4,
            "actual_categories": fare_band_unique_count,
            "quantile_cut_points": fare_bins_list,
            "duplicates_dropped": len(fare_bins_list) - 1 < 4,
            "labels_assigned": ["Low", "Medium-Low", "Medium-High", "High"] if fare_band_unique_count == 4 else None,
        },
        "engineered_features": [
            "age_was_missing (bool): indicator for whether age was imputed",
            "has_deck (bool): indicator for whether passenger had known cabin deck",
            "deck_imputed (str): deck filled with 'Unknown' for categorical modeling",
            "family_size (int): sibsp + parch + 1",
            "is_alone (bool): family_size == 1",
            "family_category (str): 'Solo', 'Small (2-4)', 'Large (5+)'",
            "age_group (str): 'Child (0-12]', 'Teen (12-18]', 'Young Adult (18-35]', 'Middle Aged (35-60]', 'Senior (60-100]'",
            "fare_band (str): Quartile fare category ('Low', 'Medium-Low', 'Medium-High', 'High')",
        ],
    }

    # 8. Export Cleaned Dataset and Audit Report
    if export_dir is None:
        module_dir = Path(__file__).resolve().parent
        export_dir = module_dir.parent / "data" / "processed"

    export_dir = Path(export_dir).resolve()
    export_dir.mkdir(parents=True, exist_ok=True)

    csv_output_path = export_dir / "titanic_cleaned.csv"
    json_output_path = export_dir / "cleaning_summary.json"

    cleaned.to_csv(csv_output_path, index=False)
    cleaning_report["exported_csv_path"] = "data/processed/titanic_cleaned.csv"

    with open(json_output_path, "w", encoding="utf-8") as f:
        json.dump(cleaning_report, f, indent=2)

    cleaning_report["exported_json_path"] = "data/processed/cleaning_summary.json"

    return cleaned, cleaning_report
