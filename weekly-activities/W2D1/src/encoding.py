"""W2D1 — Categorical Encoding Demonstrations (Label, OneHot, Ordinal).

Implements LabelEncoder on the target grade label (demonstrating why it is not
suitable as a feature predictor), OneHotEncoder on nominal student_profile with
handle_unknown='ignore', and OrdinalEncoder on ordered assignment_band and age_group.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, OrdinalEncoder

ORDINAL_COLUMNS: List[str] = ["assignment_band", "age_group"]
ORDINAL_CATEGORIES: List[List[str]] = [
    ["low", "medium", "high"],
    ["19-21", "22-24", "25-27"],
]
NOMINAL_COLUMN: str = "student_profile"


def apply_label_encoding(
    grade_train: pd.Series,
    grade_test: pd.Series,
    expected_classes: Optional[List[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, LabelEncoder, Dict[str, Any]]:
    """Fit LabelEncoder on training target grade labels and transform train/test.

    Intended strictly as a target-label encoding demonstration. The encoded
    grade values must never be used as input predictors for final_score.
    """
    train_labels = grade_train.astype(str)
    test_labels = grade_test.astype(str)

    le = LabelEncoder()
    if expected_classes is not None:
        le.fit([str(c) for c in expected_classes])
        y_grade_train_enc = le.transform(train_labels)
    else:
        y_grade_train_enc = le.fit_transform(train_labels)

    unseen_in_test = sorted(set(test_labels.unique()) - set(le.classes_))
    if unseen_in_test:
        raise ValueError(
            f"Target classes {unseen_in_test} appear in test set but were absent from "
            "training labels. Enable stratified splitting or pass expected_classes."
        )

    y_grade_test_enc = le.transform(test_labels)

    mapping = {str(cls): int(idx) for idx, cls in enumerate(le.classes_)}
    preview = [
        {"original_grade": str(orig), "encoded_label": int(enc)}
        for orig, enc in zip(grade_train.iloc[:8], y_grade_train_enc[:8])
    ]

    summary: Dict[str, Any] = {
        "purpose": "Target-label encoding demonstration on 'grade' (not used as input predictor).",
        "fitted_on": "grade_train only",
        "classes_alphabetical": [str(c) for c in le.classes_],
        "label_mapping": mapping,
        "train_distribution_encoded": {
            str(int(k)): int(v)
            for k, v in zip(*np.unique(y_grade_train_enc, return_counts=True))
        },
        "sample_preview": preview,
        "why_unsuitable_for_nominal_features": (
            "LabelEncoder assigns arbitrary integers 0..K-1 in lexicographical order "
            "(here A=0, B=1, C=2, F=3). If applied to nominal input features, downstream "
            "linear or distance-based models falsely interpret numerical order and spacing."
        ),
    }
    return y_grade_train_enc, y_grade_test_enc, le, summary


def apply_onehot_encoding(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    column: str = NOMINAL_COLUMN,
) -> Tuple[pd.DataFrame, pd.DataFrame, OneHotEncoder, Dict[str, Any]]:
    """Fit OneHotEncoder(handle_unknown='ignore') on nominal column using train only."""
    ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    train_arr = ohe.fit_transform(X_train[[column]])
    test_arr = ohe.transform(X_test[[column]])

    feature_names = [str(name) for name in ohe.get_feature_names_out([column])]
    train_ohe_df = pd.DataFrame(train_arr, columns=feature_names, index=X_train.index)
    test_ohe_df = pd.DataFrame(test_arr, columns=feature_names, index=X_test.index)

    # Demonstrate safe handling of unseen category at inference time
    unseen_probe = pd.DataFrame({column: ["Unseen_Transfer_Student"]})
    unseen_transformed = ohe.transform(unseen_probe).ravel().tolist()

    preview_rows = []
    for idx in range(min(5, len(X_train))):
        preview_rows.append(
            {
                "original_profile": str(X_train[column].iloc[idx]),
                "encoded_vector": {
                    col: float(train_ohe_df[col].iloc[idx]) for col in feature_names
                },
            }
        )

    summary: Dict[str, Any] = {
        "encoded_column": column,
        "handle_unknown": "ignore",
        "fitted_on": "X_train only",
        "categories_learned": [str(c) for c in ohe.categories_[0]],
        "output_feature_names": feature_names,
        "output_shape_train": [int(train_ohe_df.shape[0]), int(train_ohe_df.shape[1])],
        "output_shape_test": [int(test_ohe_df.shape[0]), int(test_ohe_df.shape[1])],
        "unknown_category_demo": {
            "unseen_input": "Unseen_Transfer_Student",
            "transformed_vector": [float(v) for v in unseen_transformed],
            "behavior": "Encoded cleanly as all-zero indicator vector without raising KeyError/ValueError.",
        },
        "sample_preview": preview_rows,
    }
    return train_ohe_df, test_ohe_df, ohe, summary


def apply_ordinal_encoding(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    columns: Optional[List[str]] = None,
    categories: Optional[List[List[str]]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, OrdinalEncoder, Dict[str, Any]]:
    """Fit OrdinalEncoder with explicit domain ordering on X_train only."""
    target_cols = columns if columns is not None else ORDINAL_COLUMNS
    target_cats = categories if categories is not None else ORDINAL_CATEGORIES

    ord_enc = OrdinalEncoder(
        categories=target_cats,
        handle_unknown="use_encoded_value",
        unknown_value=-1,
    )
    train_arr = ord_enc.fit_transform(X_train[target_cols])
    test_arr = ord_enc.transform(X_test[target_cols])

    out_cols = [f"{col}_ord" for col in target_cols]
    train_ord_df = pd.DataFrame(train_arr, columns=out_cols, index=X_train.index)
    test_ord_df = pd.DataFrame(test_arr, columns=out_cols, index=X_test.index)

    mappings: Dict[str, Dict[str, int]] = {}
    for col, cat_list in zip(target_cols, target_cats):
        mappings[col] = {str(label): int(code) for code, label in enumerate(cat_list)}

    summary: Dict[str, Any] = {
        "encoded_columns": target_cols,
        "output_columns": out_cols,
        "fitted_on": "X_train only",
        "explicit_category_orders": {
            col: cats for col, cats in zip(target_cols, target_cats)
        },
        "category_mappings": mappings,
        "ordering_rationale": {
            "assignment_band": "low (0-2) < medium (3-6) < high (7-9) reflects monotonically increasing coursework completion.",
            "age_group": "19-21 < 22-24 < 25-27 preserves chronological progression across age brackets.",
        },
    }
    return train_ord_df, test_ord_df, ord_enc, summary


def run_encoding_pipeline(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    grade_train: pd.Series,
    grade_test: pd.Series,
    export_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run LabelEncoder, OneHotEncoder, and OrdinalEncoder demonstrations and export JSON."""
    y_grade_train_enc, y_grade_test_enc, le, label_summary = apply_label_encoding(
        grade_train, grade_test
    )
    train_ohe_df, test_ohe_df, ohe, ohe_summary = apply_onehot_encoding(X_train, X_test)
    train_ord_df, test_ord_df, ord_enc, ord_summary = apply_ordinal_encoding(X_train, X_test)

    encoding_summary: Dict[str, Any] = {
        "label_encoder": label_summary,
        "onehot_encoder": ohe_summary,
        "ordinal_encoder": ord_summary,
        "comparison_notes": {
            "LabelEncoder": "1D target encoder (n_samples,); assigns alphabetical integers without respecting rank order; target-only.",
            "OneHotEncoder": "2D feature encoder (n_samples, n_categories); eliminates false magnitude order for nominal variables; safe unknown handling.",
            "OrdinalEncoder": "2D feature encoder (n_samples, n_features); preserves explicit user-defined order for naturally ranked categories.",
        },
    }

    if export_path is not None:
        export_path = Path(export_path)
        export_path.parent.mkdir(parents=True, exist_ok=True)
        with open(export_path, "w", encoding="utf-8") as f:
            json.dump(encoding_summary, f, indent=2)

    return {
        "summary": encoding_summary,
        "y_grade_train_enc": y_grade_train_enc,
        "y_grade_test_enc": y_grade_test_enc,
        "train_ohe_df": train_ohe_df,
        "test_ohe_df": test_ohe_df,
        "train_ord_df": train_ord_df,
        "test_ord_df": test_ord_df,
        "label_encoder": le,
        "onehot_encoder": ohe,
        "ordinal_encoder": ord_enc,
    }
