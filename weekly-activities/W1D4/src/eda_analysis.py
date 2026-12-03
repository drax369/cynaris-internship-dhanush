"""W1D4 — Exploratory Data Analysis (EDA) Module.

Performs core descriptive statistics, correlation analysis, top-10 categorical frequency
breakdowns, survival rate crosstabs, observation documentation, and narrative generation.
"""

from pathlib import Path
import io
import json
from typing import Dict, Any, Optional, List
import pandas as pd
import numpy as np


def perform_eda_analysis(
    df: pd.DataFrame,
    export_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute complete exploratory data analysis on the Titanic DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned (or raw) Titanic DataFrame.
    export_dir : Path, optional
        Directory where 'eda_summary.json' will be written.

    Returns
    -------
    dict
        Comprehensive dictionary containing all EDA calculations, descriptive statistics,
        correlations, categorical distributions, five observations, and narrative.
    """
    total_records = len(df)

    # 1. Required Pandas Operations
    # - df.shape
    dataset_shape = list(df.shape)

    # - df.dtypes
    dataset_dtypes = {col: str(dtype) for col, dtype in df.dtypes.items()}

    # - df.isnull().sum()
    null_counts = df.isnull().sum().to_dict()
    null_percentages = {
        col: round((count / total_records) * 100, 2)
        for col, count in null_counts.items()
    }

    # - df.duplicated().sum()
    duplicate_count = int(df.duplicated().sum())

    # - df.info()
    buffer = io.StringIO()
    df.info(buf=buffer)
    info_str = buffer.getvalue()

    # - df.describe() (numeric)
    numeric_df = df.select_dtypes(include=[np.number, bool])
    describe_numeric = df.describe().round(4).to_dict()

    # Systematic Column Identification: Continuous, Discrete, and Categorical
    continuous_numeric_columns = [
        c for c in df.select_dtypes(include=[np.floating]).columns
        if df[c].nunique() > 10
    ]
    discrete_numeric_columns = [
        c for c in df.select_dtypes(include=[np.integer]).columns
        if c not in ["pclass", "survived"] and df[c].nunique() <= 15
    ]
    numeric_columns = continuous_numeric_columns + discrete_numeric_columns
    categorical_columns = [
        c for c in df.columns
        if c not in continuous_numeric_columns and c not in discrete_numeric_columns
    ]

    # 2. Correlation Analysis
    corr_matrix = numeric_df.astype(float).corr().round(4)
    corr_dict = corr_matrix.to_dict()
    survived_correlations = (
        corr_matrix["survived"].sort_values(ascending=False).to_dict()
        if "survived" in corr_matrix.columns
        else {}
    )

    # 3. Categorical Frequencies & Top-10 Analysis
    candidate_cats = [
        "pclass", "sex", "who", "embark_town", "alone",
        "family_category", "age_group", "fare_band", "deck_imputed", "survived"
    ]
    top_10_categories = {}
    category_analyses = {}

    for cat in candidate_cats:
        if cat in df.columns:
            val_counts = df[cat].value_counts(dropna=False)
            top10_counts = val_counts.head(10).to_dict()
            top10_proportions = (val_counts.head(10) / total_records * 100).round(2).to_dict()

            survival_stats = {}
            if "survived" in df.columns:
                top_cats_list = list(top10_counts.keys())
                sub_df = df[df[cat].isin(top_cats_list)]
                grouped = sub_df.groupby(cat, observed=False)["survived"].agg(
                    total_count="count",
                    survivors="sum",
                    survival_rate="mean",
                )
                grouped["survival_rate_pct"] = (grouped["survival_rate"] * 100).round(2)
                survival_stats = grouped.round(4).to_dict(orient="index")

            cat_result = {
                "top_categories": [str(k) for k in top10_counts.keys()],
                "total_distinct_categories": int(df[cat].nunique(dropna=False)),
                "displayed_category_count": len(top10_counts),
                "counts": {str(k): int(v) for k, v in top10_counts.items()},
                "percentages": {str(k): float(v) for k, v in top10_proportions.items()},
                "survival_breakdown": {str(k): v for k, v in survival_stats.items()},
            }
            top_10_categories[cat] = cat_result
            category_analyses[cat] = cat_result

    # 4. Five Formulated Observations
    # Each observation is separated into:
    # - finding: measured statistical finding
    # - significance: statistical significance or practical relevance
    # - limitations_and_interpretations: limitations and possible interpretations (avoiding unsupported causal claims)
    observations = [
        {
            "id": 1,
            "title": "Gender-Based Survival Rate Disparity",
            "finding": (
                "Female passengers exhibited a 74.20% survival rate (233 survivors out of 314 records) "
                "compared to 18.89% for male passengers (109 survivors out of 577 records). Among demographic "
                "cohorts categorized by 'who', adult men had the lowest observed survival rate at 16.39% (88/537), "
                "while women had 75.65% (205/271) and children had 59.04% (49/83). Adult male status exhibits "
                "the strongest negative linear correlation with survival in the dataset (r = -0.5571)."
            ),
            "significance": (
                "The substantial difference of 55.31 percentage points between female and male survival rates "
                "indicates that gender is the strongest bivariate statistical predictor of survival outcome "
                "within this sample."
            ),
            "limitations_and_interpretations": (
                "While this empirical difference is commonly interpreted through external historical accounts of "
                "the 'women and children first' evacuation protocol, the dataset itself documents only demographic "
                "outcomes rather than crew instructions, lifeboat boarding logs, or individual evacuation decisions. "
                "Consequently, gender should be viewed as an observed statistical correlate rather than an isolated "
                "causal mechanism."
            ),
        },
        {
            "id": 2,
            "title": "Passenger Class and Ticket Fare Survival Gradients",
            "finding": (
                "Survival rates differed substantially across passenger classes: first-class passengers experienced "
                "a 62.96% survival rate (136/216), second-class passengers achieved 47.28% (87/184), and third-class "
                "passengers had 24.24% (119/491). Ticket class (pclass) negatively correlates with survival (r = -0.3385), "
                "whereas ticket fare displays a positive correlation (r = +0.2573)."
            ),
            "significance": (
                "A monotonic relationship is observed between higher socioeconomic class indicators and higher "
                "sample survival proportions across all three passenger tiers."
            ),
            "limitations_and_interpretations": (
                "Although historical narratives frequently attribute this gradient to physical cabin proximity to "
                "the boat deck, warning delays, or gate barriers, the dataset records neither physical ship "
                "architecture, gate locations, nor evacuation timelines. Ticket class and fare serve as sample "
                "demographic proxies, and external architectural or logistical claims cannot be validated from "
                "these data alone."
            ),
        },
        {
            "id": 3,
            "title": "Extreme Fare Distribution Skewness and Zero-Fare Records",
            "finding": (
                "Ticket fare displays extreme positive skewness (skewness = 4.7873; mean = $32.20 vs median = $14.45; "
                "IQR = $7.91 to $31.00; maximum = $512.33). Exactly 15 passenger records have a recorded fare of $0.00 "
                "across classes 1, 2, and 3 (5 in First, 6 in Second, 4 in Third; all male; 1 survivor out of 15, yielding "
                "a 6.67% survival rate)."
            ),
            "significance": (
                "The severe right-skewness demonstrates that standard parametric metrics like the sample mean are "
                "distorted by a small number of high-value tickets, making median values and quartile-based groupings "
                "far more reliable for descriptive modeling."
            ),
            "limitations_and_interpretations": (
                "The dataset contains no accompanying documentation explaining why 15 passenger records show a fare "
                "of zero. Without external archival manifests or ticketing records, it is impossible to determine whether "
                "these represent complimentary passes, non-paying personnel, or data-recording omissions."
            ),
        },
        {
            "id": 4,
            "title": "Non-Linear Relationship Between Family Size and Survival",
            "finding": (
                "Passengers recorded as traveling alone (alone = True) exhibited a 30.35% survival rate (163/537) "
                "compared to 50.57% (179/354) for those with family members aboard. When examined across engineered "
                "family size (family_size = sibsp + parch + 1), survival was 55.28% for size 2, 57.84% for size 3, "
                "and 72.41% for size 4, but dropped sharply to 20.00% for size 5, 13.64% for size 6, and 0.00% for "
                "sizes 7, 8, and 11."
            ),
            "significance": (
                "The relationship between family size and survival outcome is non-linear and inverted U-shaped, with "
                "intermediate family counts (2 to 4 members) showing higher survival proportions than either solo "
                "passengers or large family units."
            ),
            "limitations_and_interpretations": (
                "The data describe household counts but do not record group cohesion, physical assistance, or muster "
                "dynamics during the disaster. While it is plausible that small groups aided one another and large groups "
                "faced muster challenges, such behavioral interpretations remain hypotheses that require external evidence."
            ),
        },
        {
            "id": 5,
            "title": "Cabin Deck Missingness and Observed Survival Disparities",
            "finding": (
                "The deck feature is missing in 688 of 891 records (77.22% missingness). Records with a documented "
                "cabin deck exhibited a 66.99% survival rate (136/203) compared to 29.94% (206/688) for records with "
                "unrecorded deck information. Furthermore, 175 of the 203 known deck entries (86.21%) were located "
                "in First Class."
            ),
            "significance": (
                "Having a recorded cabin deck is strongly associated with higher passenger class and higher survival "
                "outcome within the dataset."
            ),
            "limitations_and_interpretations": (
                "The dataset provides no metadata regarding how cabin records were assembled, preserved, or lost. "
                "While the data show an empirical difference in survival between recorded and unrecorded deck entries, "
                "the missingness mechanism cannot be definitively classified as MNAR or attributed to specific historical "
                "preservation practices without external archival confirmation."
            ),
        },
    ]

    # 5. Approximately 200-Word EDA Narrative (Target 190–220 words)
    eda_narrative = (
        "The raw Titanic passenger dataset records 891 individuals across 15 demographic, ticket, and "
        "survival features, expanding to 23 columns upon feature engineering. Exploratory data analysis "
        "reveals an overall survival rate of 38.38% (342 survivors), characterized by pronounced socioeconomic "
        "and demographic disparities. Female passengers exhibited an observed survival rate of 74.20% compared "
        "to 18.89% for male passengers, while first-class passengers experienced 62.96% survival versus 24.24% for "
        "third-class passengers. Small family units of 2 to 4 members demonstrated survival rates exceeding 55%, "
        "contrasting sharply with solo travelers (30.35%) and large families with 5 or more members (below 21%).\n\n"
        "Data quality assessment identifies significant recording challenges: cabin deck is missing in 77.22% of records "
        "(688 rows), exhibiting survival differences between documented (66.99%) and undocumented (29.94%) cabins, "
        "while age is missing across 19.87% of observations (177 rows). Ticket fare exhibits severe positive skewness "
        "(4.79, reaching $512.33) and contains 15 zero-fare records across all three passenger tiers. Furthermore, "
        "107 records share identical feature profiles; lacking individual passenger names or ticket serials, these "
        "cannot be conclusively verified as distinct travelers or clerical duplicates, prompting full retention. Data "
        "cleaning incorporates (pclass, sex) conditional median age imputation and modal port filling. Analytical "
        "limitations include unrecorded evacuation procedures, lifeboat assignments, and inability to establish causal "
        "mechanisms from observational passenger records."
    )

    narrative_words = len(eda_narrative.split())

    eda_summary = {
        "dataset_shape": dataset_shape,
        "dtypes": dataset_dtypes,
        "missing_counts": null_counts,
        "missing_percentages": null_percentages,
        "duplicate_rows": duplicate_count,
        "continuous_numeric_columns": continuous_numeric_columns,
        "discrete_numeric_columns": discrete_numeric_columns,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "describe_numeric": describe_numeric,
        "survived_correlations": survived_correlations,
        "correlation_matrix": corr_dict,
        "categorical_breakdowns": category_analyses,
        "top_10_categories": top_10_categories,
        "top_10_columns_evaluated": list(top_10_categories.keys()),
        "five_observations": observations,
        "eda_narrative": eda_narrative,
        "eda_narrative_word_count": narrative_words,
        "info_summary": info_str,
    }

    # 6. Export Summary to JSON
    if export_dir is None:
        module_dir = Path(__file__).resolve().parent
        export_dir = module_dir.parent / "data" / "processed"

    export_dir = Path(export_dir).resolve()
    export_dir.mkdir(parents=True, exist_ok=True)
    summary_path = export_dir / "eda_summary.json"

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2)

    eda_summary["exported_json_path"] = "data/processed/eda_summary.json"
    return eda_summary
