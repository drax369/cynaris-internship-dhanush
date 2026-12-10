"""W2D1 — Unified Scikit-Learn Preprocessing & Feature Selection Pipeline.

Composes SimpleImputer, deterministic input feature engineering, StandardScaler
(or any configurable scikit-learn scaler), OrdinalEncoder, OneHotEncoder, and
SelectKBest(score_func=f_regression, k=5) inside an atomic, DataFrame-preserving
`sklearn.pipeline.Pipeline` + `ColumnTransformer` architecture.
"""

from typing import Any, List, Optional
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

from src.data_loader import GRADE_LABEL_COLUMN, TARGET_COLUMN
from src.encoding import ORDINAL_CATEGORIES
from src.preprocessing import (
    AGE_GROUP_BINS,
    AGE_GROUP_LABELS,
    ASSIGNMENT_BAND_BINS,
    ASSIGNMENT_BAND_LABELS,
    assign_student_profile,
)

FORBIDDEN_LEAKAGE_COLUMNS = {TARGET_COLUMN, GRADE_LABEL_COLUMN, "grade_encoded"}
BASE_NUMERIC_COLUMNS: List[str] = ["age", "study_hrs", "assignments", "midterm"]


def _reject_target_leakage(df: pd.DataFrame) -> None:
    """Raise ValueError if target or target-derived columns appear in predictor DataFrame."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Unified pipeline expects a pandas DataFrame input.")
    leaked = set(df.columns) & FORBIDDEN_LEAKAGE_COLUMNS
    if leaked:
        raise ValueError(
            f"Target leakage blocked in unified pipeline: {sorted(leaked)} must not enter X."
        )


def _compute_missing_flag(df: pd.DataFrame) -> pd.DataFrame:
    """Create binary indicator column for missing study_hrs prior to imputation."""
    return pd.DataFrame(
        {"study_hrs_was_missing": df["study_hrs"].isna().astype(int)},
        index=df.index,
    )


def _missing_flag_feature_names(transformer: Any, input_features: Any) -> np.ndarray:
    """Feature name callback for FunctionTransformer missing-indicator step."""
    return np.asarray(["study_hrs_was_missing"], dtype=object)


class TargetLeakageGuard(BaseEstimator, TransformerMixin):
    """Fail-fast entry guard blocking target or target-derived columns from X."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "TargetLeakageGuard":
        _reject_target_leakage(X)
        self.feature_names_in_ = np.asarray(list(X.columns), dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        _reject_target_leakage(X)
        return X

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return self.feature_names_in_


class StudentFeatureEngineer(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer engineering input-only categorical features after imputation.

    Reuses the exact boundary and profile logic from `src.preprocessing` while
    preserving DataFrame column names for downstream `ColumnTransformer` selection.
    If `student_profile` is already supplied (e.g., to probe unseen profile strings),
    it can be preserved when `preserve_existing_profile=True`.
    """

    def __init__(self, preserve_existing_profile: bool = False) -> None:
        self.preserve_existing_profile = preserve_existing_profile

    def fit(self, X: pd.DataFrame, y: Any = None) -> "StudentFeatureEngineer":
        _reject_target_leakage(X)
        self.feature_names_in_ = np.asarray(list(X.columns), dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        _reject_target_leakage(X)
        out = X.copy(deep=True)

        if out["assignments"].isna().any() or (out["assignments"] < 0).any():
            raise ValueError("'assignments' must be non-null and non-negative.")
        if out["age"].isna().any() or (out["age"] <= 0).any():
            raise ValueError("'age' must be non-null and positive.")

        assign_cats = pd.cut(
            out["assignments"].astype(float),
            bins=ASSIGNMENT_BAND_BINS,
            labels=ASSIGNMENT_BAND_LABELS,
            right=True,
        )
        age_cats = pd.cut(
            out["age"].astype(float),
            bins=AGE_GROUP_BINS,
            labels=AGE_GROUP_LABELS,
            right=True,
        )
        if assign_cats.isna().any() or age_cats.isna().any():
            raise ValueError("Out-of-domain category detected during pd.cut engineering.")

        out["assignment_band"] = assign_cats.astype(str)
        out["age_group"] = age_cats.astype(str)

        if not (self.preserve_existing_profile and "student_profile" in out.columns):
            out = assign_student_profile(out)

        return out

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        cols = list(self.feature_names_in_)
        for added_col in ["assignment_band", "age_group", "student_profile"]:
            if added_col not in cols:
                cols.append(added_col)
        return np.asarray(cols, dtype=object)


def build_sklearn_preprocessing_pipeline(
    scaler: Optional[Any] = None,
    k: int = 5,
    preserve_existing_profile: bool = False,
) -> Pipeline:
    """Build a unified, leakage-safe sklearn Pipeline with ColumnTransformer & SelectKBest.

    Stage flow:
    1. `impute_stage` (ColumnTransformer):
       - Fits median `SimpleImputer` strictly on training `study_hrs`.
       - Extracts `study_hrs_was_missing` indicator prior to imputation.
       - Passes `age`, `assignments`, `midterm` unchanged.
    2. `feature_engineering` (`StudentFeatureEngineer`):
       - Engineers `assignment_band`, `age_group`, and `student_profile`
         using post-imputation values and open upper boundaries.
    3. `encode_and_scale` (ColumnTransformer):
       - Scales `['age', 'study_hrs', 'assignments', 'midterm']` with configured scaler
         (defaults to `StandardScaler()`).
       - Passes `study_hrs_was_missing` unchanged.
       - Applies `OrdinalEncoder` with explicit rank order to `['assignment_band', 'age_group']`.
       - Applies `OneHotEncoder(handle_unknown='ignore')` to `['student_profile']`.
    4. `feature_selection` (`SelectKBest(score_func=f_regression, k=k)`):
       - Fits univariate regression selector on training inputs & `y_train` only.

    Parameters
    ----------
    scaler : sklearn transformer, optional
        Continuous feature scaler. Defaults to `StandardScaler()`.
    k : int, default=5
        Number of top univariate predictors selected by `SelectKBest`.
    preserve_existing_profile : bool, default=False
        If True, preserves a pre-populated `student_profile` column in `X`
        (useful for testing `OneHotEncoder(handle_unknown='ignore')` directly).

    Returns
    -------
    sklearn.pipeline.Pipeline
        Unfitted, DataFrame-compatible end-to-end preprocessing pipeline.
    """
    chosen_scaler = clone(scaler) if scaler is not None else StandardScaler()

    impute_stage = ColumnTransformer(
        transformers=[
            ("study_hrs_imputer", SimpleImputer(strategy="median"), ["study_hrs"]),
            (
                "missing_flag",
                FunctionTransformer(
                    func=_compute_missing_flag,
                    feature_names_out=_missing_flag_feature_names,
                ),
                ["study_hrs"],
            ),
            ("base_passthrough", "passthrough", ["age", "assignments", "midterm"]),
        ],
        remainder="passthrough" if preserve_existing_profile else "drop",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")

    encode_and_scale = ColumnTransformer(
        transformers=[
            ("numeric_scaler", chosen_scaler, BASE_NUMERIC_COLUMNS),
            ("missing_indicator", "passthrough", ["study_hrs_was_missing"]),
            (
                "ordinal_encoder",
                OrdinalEncoder(
                    categories=ORDINAL_CATEGORIES,
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
                ["assignment_band", "age_group"],
            ),
            (
                "nominal_ohe",
                OneHotEncoder(sparse_output=False, handle_unknown="ignore"),
                ["student_profile"],
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")

    pipeline = Pipeline(
        steps=[
            ("leakage_guard", TargetLeakageGuard()),
            ("impute_stage", impute_stage),
            (
                "feature_engineering",
                StudentFeatureEngineer(preserve_existing_profile=preserve_existing_profile),
            ),
            ("encode_and_scale", encode_and_scale),
            ("feature_selection", SelectKBest(score_func=f_regression, k=k)),
        ]
    ).set_output(transform="pandas")

    return pipeline
