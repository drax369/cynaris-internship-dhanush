"""W2D1 — Feature Engineering, Train/Test Splitting, and Leakage-Safe Imputation.

Implements deterministic input-only feature engineering with open-ended upper
category boundaries, validated train/test splitting before fitting any
dataset-dependent transformations, and training-set-only median imputation.
"""

from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

from src.data_loader import GRADE_LABEL_COLUMN, TARGET_COLUMN

ASSIGNMENT_BAND_BINS: List[float] = [-1.0, 2.0, 6.0, float("inf")]
ASSIGNMENT_BAND_LABELS: List[str] = ["low", "medium", "high"]

AGE_GROUP_BINS: List[float] = [0.0, 21.0, 24.0, float("inf")]
AGE_GROUP_LABELS: List[str] = ["19-21", "22-24", "25-27"]

STUDY_HRS_PROFILE_THRESHOLD: float = 4.5
ASSIGNMENTS_PROFILE_THRESHOLD: int = 5


def engineer_deterministic_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create deterministic input-only engineered features without target access.

    Uses open upper bin boundaries (`float("inf")`) for assignments (>= 7 -> 'high')
    and age (>= 25 -> '25-27') while explicitly rejecting missing or invalid negative
    inputs so literal `"nan"` category strings can never be silently produced.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame containing at least age, study_hrs, and assignments.

    Returns
    -------
    pd.DataFrame
        Copy of df augmented with assignment_band, age_group, and
        study_hrs_was_missing indicator.
    """
    engineered = df.copy(deep=True)

    if engineered["assignments"].isna().any():
        raise ValueError("Cannot engineer assignment_band: 'assignments' contains missing values.")
    if (engineered["assignments"] < 0).any():
        raise ValueError("Cannot engineer assignment_band: 'assignments' contains negative values.")

    if engineered["age"].isna().any():
        raise ValueError("Cannot engineer age_group: 'age' contains missing values.")
    if (engineered["age"] <= 0).any():
        raise ValueError("Cannot engineer age_group: 'age' must be positive.")

    # Discretize assignments: low (0-2), medium (3-6), high (7+)
    assignment_cats = pd.cut(
        engineered["assignments"].astype(float),
        bins=ASSIGNMENT_BAND_BINS,
        labels=ASSIGNMENT_BAND_LABELS,
        right=True,
    )
    if assignment_cats.isna().any():
        raise ValueError("Unexpected unbinned values in 'assignments' during assignment_band creation.")
    engineered["assignment_band"] = assignment_cats.astype(str)

    # Discretize age: 19-21 (<=21), 22-24 (22-24), 25-27 (25+)
    age_cats = pd.cut(
        engineered["age"].astype(float),
        bins=AGE_GROUP_BINS,
        labels=AGE_GROUP_LABELS,
        right=True,
    )
    if age_cats.isna().any():
        raise ValueError("Unexpected unbinned values in 'age' during age_group creation.")
    engineered["age_group"] = age_cats.astype(str)

    # Preserve binary missingness indicator before imputation
    engineered["study_hrs_was_missing"] = engineered["study_hrs"].isna().astype(int)

    return engineered


def assign_student_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Derive nominal student_profile categories from imputed study_hrs and assignments.

    Uses fixed domain thresholds (study_hrs >= 4.5, assignments >= 5) rather than
    dataset quantiles so assignment remains strictly row-independent once study_hrs
    has been imputed on the training set.
    """
    if df["study_hrs"].isna().any():
        raise ValueError(
            "assign_student_profile must be called after study_hrs imputation "
            "so no missing study_hrs values remain."
        )

    out = df.copy(deep=True)
    high_study = out["study_hrs"] >= STUDY_HRS_PROFILE_THRESHOLD
    high_assign = out["assignments"] >= ASSIGNMENTS_PROFILE_THRESHOLD

    out["student_profile"] = np.where(
        high_study,
        np.where(high_assign, "Intensive_Consistent", "Focused_Scholar"),
        np.where(high_assign, "Task_Oriented", "Light_Engagement"),
    )
    return out


def split_train_test(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    stratify_by_grade: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series]:
    """Split predictors and targets prior to fitting any preprocessing transformers.

    Explicitly separates `final_score` (regression target) and `grade` (target-derived
    categorical label) from candidate input features to prevent target leakage.
    If `stratify_by_grade=True` (or if an unstratified split drops a target class
    from `grade_train`), stratification uses `grade` solely for split balancing and
    never includes `grade` in `X_train` or `X_test`.
    """
    if isinstance(test_size, bool) or not isinstance(test_size, (int, float)):
        raise ValueError(f"test_size must be a float in (0, 1), got {test_size!r}.")
    test_size_val = float(test_size)
    if not (0.0 < test_size_val < 1.0):
        raise ValueError(f"test_size must satisfy 0 < test_size < 1, got {test_size_val}.")

    predictor_cols = [
        c for c in df.columns if c not in {TARGET_COLUMN, GRADE_LABEL_COLUMN}
    ]
    X = df[predictor_cols].copy(deep=True)
    y_score = df[TARGET_COLUMN].copy(deep=True)
    y_grade = df[GRADE_LABEL_COLUMN].astype(str).copy(deep=True)

    stratify_target = y_grade if stratify_by_grade else None
    X_train, X_test, y_train, y_test, grade_train, grade_test = train_test_split(
        X,
        y_score,
        y_grade,
        test_size=test_size_val,
        random_state=random_state,
        stratify=stratify_target,
    )

    # Guard against a rare target class missing from grade_train on unstratified splits
    if not stratify_by_grade and not set(grade_test.unique()).issubset(set(grade_train.unique())):
        X_train, X_test, y_train, y_test, grade_train, grade_test = train_test_split(
            X,
            y_score,
            y_grade,
            test_size=test_size_val,
            random_state=random_state,
            stratify=y_grade,
        )

    return (
        X_train.copy(deep=True),
        X_test.copy(deep=True),
        y_train.copy(deep=True),
        y_test.copy(deep=True),
        grade_train.copy(deep=True),
        grade_test.copy(deep=True),
    )


def fit_apply_imputation_and_profiles(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, SimpleImputer, Dict[str, Any]]:
    """Fit median SimpleImputer strictly on X_train['study_hrs'] and derive profiles.

    Never drops rows with missing study_hrs and never computes statistics across
    the combined train+test dataset.
    """
    train_df = X_train.copy(deep=True)
    test_df = X_test.copy(deep=True)

    train_missing_before = int(train_df["study_hrs"].isna().sum())
    test_missing_before = int(test_df["study_hrs"].isna().sum())

    # Preserve raw study_hrs for transparent comparison
    train_df["study_hrs_raw"] = train_df["study_hrs"]
    test_df["study_hrs_raw"] = test_df["study_hrs"]

    imputer = SimpleImputer(strategy="median")
    train_df["study_hrs"] = imputer.fit_transform(train_df[["study_hrs"]]).ravel()
    test_df["study_hrs"] = imputer.transform(test_df[["study_hrs"]]).ravel()

    train_df["study_hrs"] = train_df["study_hrs"].round(2)
    test_df["study_hrs"] = test_df["study_hrs"].round(2)

    # Derive nominal student_profile after leakage-safe imputation
    train_df = assign_student_profile(train_df)
    test_df = assign_student_profile(test_df)

    train_median = float(imputer.statistics_[0])

    report: Dict[str, Any] = {
        "strategy": "median",
        "imputed_column": "study_hrs",
        "fitted_on": "X_train only (leakage-safe)",
        "train_fitted_median": round(train_median, 4),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_missing_before": train_missing_before,
        "test_missing_before": test_missing_before,
        "train_missing_after": int(train_df["study_hrs"].isna().sum()),
        "test_missing_after": int(test_df["study_hrs"].isna().sum()),
        "records_dropped": 0,
        "profile_thresholds": {
            "study_hrs_cutoff": STUDY_HRS_PROFILE_THRESHOLD,
            "assignments_cutoff": ASSIGNMENTS_PROFILE_THRESHOLD,
        },
        "train_profile_counts": {
            str(k): int(v) for k, v in train_df["student_profile"].value_counts().items()
        },
        "test_profile_counts": {
            str(k): int(v) for k, v in test_df["student_profile"].value_counts().items()
        },
    }

    return train_df, test_df, imputer, report
