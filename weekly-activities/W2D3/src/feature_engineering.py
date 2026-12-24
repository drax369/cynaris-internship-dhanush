"""W2D3 — Domain-Grounded Input Feature Engineering Module.

Derives six leak-free input predictors from W2D2 cleaned student attributes:
- study_hrs_per_assignment (with has_zero_assignments zero-denominator guard flag)
- workload_efficiency_index
- prep_intensity_score
- midterm_per_study_hr
- is_collaborative_study
"""

from __future__ import annotations

from typing import Dict
import numpy as np
import pandas as pd

ENGINEERED_FEATURES: Dict[str, str] = {
    "has_zero_assignments": "(assignments == 0).astype(int) — distinguishes zero-assignment records from single-assignment records when safe denominator clipping is applied.",
    "study_hrs_per_assignment": "study_hrs / max(assignments, 1) — measures weekly study allocation per task using a non-zero denominator guard.",
    "workload_efficiency_index": "study_hrs * (assignments + 1) — captures combined study time and assignment volume without collapsing to 0 when assignments == 0.",
    "prep_intensity_score": "0.5 * (study_hrs / 8.0) + 0.5 * (midterm / 100.0) — normalized composite combining prior study effort and midterm readiness.",
    "midterm_per_study_hr": "midterm / study_hrs (guarded where study_hrs > 0) — captures midterm exam points earned per reported study hour.",
    "is_collaborative_study": "(study_mode == 'Group_Study').astype(int) — binary indicator isolating collaborative study mode without target access.",
}


def engineer_student_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create six input-only engineered features with strict zero-denominator and invalid-value checks."""
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("Input must be a non-empty pandas DataFrame.")

    required = ["age", "study_hrs", "assignments", "midterm", "study_mode"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required predictor columns: {missing}")

    if df[required].isna().any().any():
        raise ValueError("Input predictors contain missing values; run W2D2 cleaning first.")
    if (df["study_hrs"] <= 0).any() or not np.isfinite(df["study_hrs"]).all():
        raise ValueError("study_hrs must be strictly positive and finite.")
    if (df["assignments"] < 0).any():
        raise ValueError("assignments must be non-negative.")
    if (df["midterm"] < 0).any():
        raise ValueError("midterm must be non-negative.")

    out = df.copy(deep=True)

    # 1-2. Zero-assignment flag & safe study hours per assignment
    assignments_num = out["assignments"].astype(float)
    study_num = out["study_hrs"].astype(float)
    midterm_num = out["midterm"].astype(float)

    out["has_zero_assignments"] = (assignments_num == 0).astype(int)
    safe_assignments = np.maximum(assignments_num, 1.0)
    out["study_hrs_per_assignment"] = (study_num / safe_assignments).round(4)

    # 3. Multiplicative effort index
    out["workload_efficiency_index"] = (study_num * (assignments_num + 1.0)).round(4)

    # 4. Bounded composite preparation intensity
    out["prep_intensity_score"] = ((study_num / 8.0) * 0.5 + (midterm_num / 100.0) * 0.5).round(4)

    # 5. Midterm score per study hour (safe denominator already verified > 0)
    safe_study = np.where(study_num > 0.0, study_num, 1.0)
    out["midterm_per_study_hr"] = (midterm_num / safe_study).round(4)

    # 6. Binary collaborative study mode indicator
    out["is_collaborative_study"] = (out["study_mode"].astype(str) == "Group_Study").astype(int)

    if int(out[list(ENGINEERED_FEATURES.keys())].isna().sum().sum()) != 0:
        raise RuntimeError("Feature engineering produced unexpected missing values.")

    return out
