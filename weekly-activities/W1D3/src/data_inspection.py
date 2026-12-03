"""Data inspection, statistical analysis, and matrix operations using NumPy.

This module provides functions to:
1. Inspect NumPy array anatomy (dimensions, shapes, memory consumption, dtypes).
2. Calculate feature-wise descriptive statistics (mean, std, min, max, median, percentiles).
3. Demonstrate array slicing, indexing, and striding.
4. Demonstrate single-condition and multi-condition boolean masking with strict schema validation.
5. Perform linear algebraic matrix operations (addition, matrix multiplication A @ B, transpose, covariance).
6. Implement column-wise Z-score normalization via NumPy broadcasting with safe zero-variance handling.
"""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np


# ---------------------------------------------------------------------------
# Array Metadata Inspection
# ---------------------------------------------------------------------------

def inspect_array_metadata(arr: np.ndarray, name: str = "Feature Array") -> Dict[str, Any]:
    """Inspect and report core structural properties of a NumPy ndarray.

    Parameters
    ----------
    arr : np.ndarray
        NumPy array to inspect.
    name : str, default='Feature Array'
        Descriptive label for the array.

    Returns
    -------
    Dict[str, Any]
        Dictionary of structural metadata (shape, ndim, size, dtype, itemsize, total_nbytes).

    Raises
    ------
    TypeError
        If arr is not an instance of np.ndarray.
    """
    if not isinstance(arr, np.ndarray):
        raise TypeError(f"Expected np.ndarray, got {type(arr).__name__}")

    return {
        "name": name,
        "shape": arr.shape,
        "ndim": arr.ndim,
        "size": arr.size,
        "dtype": str(arr.dtype),
        "itemsize_bytes": arr.itemsize,
        "total_nbytes": arr.nbytes,
    }


# ---------------------------------------------------------------------------
# Descriptive Statistics
# ---------------------------------------------------------------------------

def calculate_descriptive_statistics(
    features: np.ndarray,
    feature_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Calculate column-wise descriptive statistics for a 2D numerical array.

    Parameters
    ----------
    features : np.ndarray
        2D array of shape (N, D).
    feature_names : List[str], optional
        List of D feature names. Defaults to ['Feature_0', 'Feature_1', ...].

    Returns
    -------
    Dict[str, Any]
        Dictionary mapping feature names to their respective descriptive metrics.

    Raises
    ------
    TypeError
        If features is not an np.ndarray or is not of numeric dtype.
    ValueError
        If features is not 2D, is empty, contains non-finite values (NaN/Inf),
        or feature_names length does not match column count.
    """
    if not isinstance(features, np.ndarray):
        raise TypeError(f"Expected np.ndarray, got {type(features).__name__}")

    if np.iscomplexobj(features) or not np.issubdtype(features.dtype, np.number):
        raise TypeError(f"Features array must be real numeric, got dtype {features.dtype}")

    if features.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {features.shape}")

    if features.size == 0 or features.shape[0] == 0 or features.shape[1] == 0:
        raise ValueError("Cannot calculate descriptive statistics on an empty array.")

    if not np.all(np.isfinite(features)):
        raise ValueError("Features array contains non-finite values (NaN or Inf).")

    num_cols = features.shape[1]
    if feature_names is None:
        feature_names = [f"Feature_{i}" for i in range(num_cols)]
    else:
        if not isinstance(feature_names, list):
            raise TypeError(f"feature_names must be a list, got {type(feature_names).__name__}")
        if not all(isinstance(name, str) and name.strip() != "" for name in feature_names):
            raise ValueError("All elements in feature_names must be non-empty strings.")
        if len(feature_names) != len(set(feature_names)):
            raise ValueError(f"feature_names contains duplicate elements: {feature_names}")

    if len(feature_names) != num_cols:
        raise ValueError(
            f"Length of feature_names ({len(feature_names)}) does not match columns ({num_cols})"
        )

    stats_report: Dict[str, Any] = {}

    means = np.mean(features, axis=0)
    stds = np.std(features, axis=0)
    variances = np.var(features, axis=0)
    mins = np.min(features, axis=0)
    maxs = np.max(features, axis=0)
    medians = np.median(features, axis=0)
    p25 = np.percentile(features, 25, axis=0)
    p75 = np.percentile(features, 75, axis=0)

    for i, name in enumerate(feature_names):
        stats_report[name] = {
            "mean": float(means[i]),
            "std": float(stds[i]),
            "variance": float(variances[i]),
            "min": float(mins[i]),
            "max": float(maxs[i]),
            "median": float(medians[i]),
            "p25": float(p25[i]),
            "p75": float(p75[i]),
        }

    return stats_report


# ---------------------------------------------------------------------------
# Slicing and Indexing
# ---------------------------------------------------------------------------

def demonstrate_slicing_and_indexing(features: np.ndarray) -> Dict[str, np.ndarray]:
    """Demonstrate dimensional slicing, row/column extraction, and striding.

    Parameters
    ----------
    features : np.ndarray
        2D feature matrix of shape (N, D). Requires N >= 10 and D >= 3.

    Returns
    -------
    Dict[str, np.ndarray]
        Dictionary of sliced subsets.

    Raises
    ------
    TypeError
        If features is not a numeric np.ndarray.
    ValueError
        If features is not 2D, contains non-finite values, or has insufficient dimensions.
    """
    if not isinstance(features, np.ndarray):
        raise TypeError(f"Expected np.ndarray, got {type(features).__name__}")

    if np.iscomplexobj(features) or not np.issubdtype(features.dtype, np.number):
        raise TypeError(f"Features array must be real numeric, got dtype {features.dtype}")

    if features.ndim != 2:
        raise ValueError(f"Expected 2D array, got {features.ndim}D")

    if features.shape[0] < 10 or features.shape[1] < 3:
        raise ValueError("Features array requires at least 10 rows and 3 columns.")

    if not np.all(np.isfinite(features)):
        raise ValueError("Features array contains non-finite values (NaN or Inf).")

    return {
        "first_5_rows": features[:5, :],
        "temperature_channel": features[:, 0],
        "humidity_channel": features[:, 1],
        "pressure_channel": features[:, 2],
        "submatrix_sample": features[5:10, 0:2],
        "strided_sample_every_10": features[::10, :],
    }


# ---------------------------------------------------------------------------
# Boolean Masking
# ---------------------------------------------------------------------------

def demonstrate_boolean_masking(
    features: np.ndarray,
    feature_names: List[str],
) -> Dict[str, Any]:
    """Demonstrate boolean masking for anomaly filtering and conditional extraction.

    Validates:
    - features is a numeric 2D ndarray.
    - feature_names length exactly matches features column count.
    - feature_names elements are unique without duplicate names.
    - Required feature names 'temperature' and 'humidity' exist in feature_names.

    Parameters
    ----------
    features : np.ndarray
        2D feature array of shape (N, D).
    feature_names : List[str]
        Names of the features corresponding to columns. Must contain 'temperature'
        and 'humidity'.

    Returns
    -------
    Dict[str, Any]
        Dictionary containing boolean masks, matching record counts, and filtered arrays.

    Raises
    ------
    TypeError
        If inputs are not of expected types or features is non-numeric.
    ValueError
        If features is not 2D, is empty, contains non-finite values, column count
        does not match feature_names length, feature_names contains duplicates,
        or required column names are missing.
    """
    if not isinstance(features, np.ndarray):
        raise TypeError(f"Expected np.ndarray, got {type(features).__name__}")

    if np.iscomplexobj(features) or not np.issubdtype(features.dtype, np.number):
        raise TypeError(f"Features array must be real numeric, got dtype {features.dtype}")

    if not isinstance(feature_names, list):
        raise TypeError(f"Expected list for feature_names, got {type(feature_names).__name__}")

    if features.ndim != 2:
        raise ValueError(f"Expected 2D array, got {features.ndim}D")

    if features.size == 0 or features.shape[0] == 0 or features.shape[1] == 0:
        raise ValueError("Cannot perform boolean masking on empty features array.")

    if not np.all(np.isfinite(features)):
        raise ValueError("Features array contains non-finite values (NaN or Inf).")

    if len(feature_names) != features.shape[1]:
        raise ValueError(
            f"Length of feature_names ({len(feature_names)}) does not match "
            f"column count ({features.shape[1]})."
        )

    if len(feature_names) != len(set(feature_names)):
        raise ValueError(f"feature_names contains duplicate elements: {feature_names}")

    if "temperature" not in feature_names or "humidity" not in feature_names:
        raise ValueError(
            f"Required feature names 'temperature' and 'humidity' must be present in feature_names: {feature_names}"
        )

    temp_idx = feature_names.index("temperature")
    humid_idx = feature_names.index("humidity")

    temp_arr = features[:, temp_idx]
    humid_arr = features[:, humid_idx]

    # Values above average
    temp_mean = np.mean(temp_arr)
    above_average_temp_mask = temp_arr > temp_mean
    above_average_temps = temp_arr[above_average_temp_mask]

    # Multi-condition masking: Elevated temperature AND low humidity
    multi_condition_mask = (temp_arr > 24.5) & (humid_arr < 55.0)
    multi_condition_records = features[multi_condition_mask]

    return {
        "temp_mean": float(temp_mean),
        "above_average_temp_mask": above_average_temp_mask,
        "above_average_temp_count": int(np.sum(above_average_temp_mask)),
        "above_average_temps": above_average_temps,
        "multi_condition_mask": multi_condition_mask,
        "multi_condition_count": int(np.sum(multi_condition_mask)),
        "multi_condition_records": multi_condition_records,
    }


# ---------------------------------------------------------------------------
# Matrix Operations
# ---------------------------------------------------------------------------

def demonstrate_matrix_operations(
    matrix_a: np.ndarray,
    matrix_b: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Demonstrate matrix addition, matrix multiplication (A @ B), and transposition.

    Parameters
    ----------
    matrix_a : np.ndarray
        First 2D matrix of shape (M, K).
    matrix_b : np.ndarray
        Second 2D matrix of shape (M, K) for addition, and shape (K, P) for multiplication.
        For square matrices (e.g., 2x2), both addition and multiplication are defined.

    Returns
    -------
    Dict[str, np.ndarray]
        Dictionary of computed linear algebraic results:
        - 'addition': matrix_a + matrix_b
        - 'transpose_a': matrix_a.T
        - 'multiplication': matrix_a @ matrix_b

    Raises
    ------
    TypeError
        If either matrix is not an np.ndarray or is non-numeric.
    ValueError
        If matrices are not 2D, are empty, contain non-finite values, or have
        incompatible shapes for addition or multiplication.
    """
    if not isinstance(matrix_a, np.ndarray) or not isinstance(matrix_b, np.ndarray):
        raise TypeError("Both matrix_a and matrix_b must be np.ndarray instances.")

    if (
        np.iscomplexobj(matrix_a)
        or not np.issubdtype(matrix_a.dtype, np.number)
        or np.iscomplexobj(matrix_b)
        or not np.issubdtype(matrix_b.dtype, np.number)
    ):
        raise TypeError("Both matrix_a and matrix_b must be real numeric ndarrays.")

    if matrix_a.ndim != 2 or matrix_b.ndim != 2:
        raise ValueError(
            f"Both matrices must be 2D, got A: {matrix_a.ndim}D, B: {matrix_b.ndim}D"
        )

    if matrix_a.size == 0 or matrix_b.size == 0:
        raise ValueError("Cannot perform matrix operations on empty matrices.")

    if not np.all(np.isfinite(matrix_a)) or not np.all(np.isfinite(matrix_b)):
        raise ValueError("Matrices contain non-finite values (NaN or Inf).")

    # 1. Matrix Addition (A + B)
    if matrix_a.shape != matrix_b.shape:
        raise ValueError(
            f"Shape mismatch for addition: {matrix_a.shape} vs {matrix_b.shape}"
        )
    matrix_sum = matrix_a + matrix_b

    # 2. Transpose (A.T)
    matrix_a_transpose = matrix_a.T

    # 3. Matrix Multiplication (A @ B)
    if matrix_a.shape[1] != matrix_b.shape[0]:
        raise ValueError(
            f"Incompatible shapes for matrix multiplication: "
            f"matrix_a {matrix_a.shape} and matrix_b {matrix_b.shape}. "
            f"Inner dimensions must match: {matrix_a.shape[1]} != {matrix_b.shape[0]}"
        )
    matrix_product = matrix_a @ matrix_b

    return {
        "addition": matrix_sum,
        "transpose_a": matrix_a_transpose,
        "multiplication": matrix_product,
    }


def compute_feature_covariance(features: np.ndarray) -> np.ndarray:
    """Compute the sample covariance matrix for numeric features using matrix math.

    Formula:
        Cov(X) = (1 / (N - 1)) * (X - mean(X))^T @ (X - mean(X))

    Parameters
    ----------
    features : np.ndarray
        2D array of shape (N, D). Requires N >= 2 samples and D >= 1 features.

    Returns
    -------
    np.ndarray
        D x D sample covariance matrix.

    Raises
    ------
    TypeError
        If features is not a numeric np.ndarray.
    ValueError
        If features is not 2D, has fewer than 2 rows, fewer than 1 column,
        or contains non-finite values.
    """
    if not isinstance(features, np.ndarray):
        raise TypeError(f"Expected np.ndarray, got {type(features).__name__}")

    if np.iscomplexobj(features) or not np.issubdtype(features.dtype, np.number):
        raise TypeError(f"Features array must be real numeric, got dtype {features.dtype}")

    if features.ndim != 2:
        raise ValueError(f"Features must be 2D, got {features.ndim}D")

    if features.shape[1] == 0:
        raise ValueError("Features array must have at least 1 feature (column) to compute covariance.")

    n_samples = features.shape[0]
    if n_samples < 2:
        raise ValueError("At least 2 samples required to compute sample covariance.")

    if not np.all(np.isfinite(features)):
        raise ValueError("Features array contains non-finite values (NaN or Inf).")

    # Center the features: (N, D) - (D,)
    centered = features - np.mean(features, axis=0)

    # Matrix multiplication: (D, N) @ (N, D) -> (D, D)
    covariance_matrix = (centered.T @ centered) / (n_samples - 1)
    return covariance_matrix


# ---------------------------------------------------------------------------
# Broadcasting & Safe Z-Score Normalization
# ---------------------------------------------------------------------------

def zscore_normalize_features(
    features: np.ndarray,
    eps: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Perform column-wise Z-score normalization using NumPy broadcasting.

    Broadcasting Mechanics:
    - `features` has shape (N, D)
    - `col_means` has shape (D,) -> broadcast across rows along axis 0
    - `col_stds` has shape (D,)  -> broadcast across rows along axis 0
    - `(features - col_means)` subtracts each feature mean from every row.
    - Zero-Variance Safety: Any constant column where std < eps has its divisor
      clamped to 1.0, and its normalized column values explicitly set to 0.0.
      This completely prevents division-by-zero, NaNs, or Inf values.

    Parameters
    ----------
    features : np.ndarray
        2D numeric feature matrix of shape (N, D).
    eps : float, default=1e-8
        Positive finite threshold below which standard deviation is treated as zero.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, np.ndarray]
        - normalized_features: 2D array of shape (N, D)
        - col_means: 1D array of shape (D,)
        - col_stds: 1D array of shape (D,)

    Raises
    ------
    TypeError
        If features is not a numeric np.ndarray.
    ValueError
        If features is not 2D, is empty, contains non-finite values, or eps is invalid.
    """
    if not isinstance(features, np.ndarray):
        raise TypeError(f"Expected np.ndarray, got {type(features).__name__}")

    if np.iscomplexobj(features) or not np.issubdtype(features.dtype, np.number):
        raise TypeError(f"Features array must be real numeric, got dtype {features.dtype}")

    if features.ndim != 2:
        raise ValueError(f"Features array must be 2-dimensional, got {features.ndim}D")

    if features.size == 0 or features.shape[0] == 0 or features.shape[1] == 0:
        raise ValueError("Cannot normalize an empty features array.")

    if not np.all(np.isfinite(features)):
        raise ValueError("Features array contains non-finite values (NaN or Inf).")

    if isinstance(eps, bool) or not (isinstance(eps, (int, float)) and eps > 0 and np.isfinite(eps)):
        raise ValueError(f"eps must be a positive finite number, got {eps}")

    col_means = np.mean(features, axis=0)
    col_stds = np.std(features, axis=0)

    # Safe standard deviation handling for constant (zero-variance) columns:
    safe_stds = col_stds.copy()
    zero_var_mask = safe_stds < eps
    safe_stds[zero_var_mask] = 1.0  # Safe divisor prevents 0 / 0 NaN or Inf

    # Broadcasted Z-score standardization: (N, D) - (D,) / (D,)
    normalized_features = (features - col_means) / safe_stds

    # Explicitly enforce 0.0 for any detected constant columns
    if np.any(zero_var_mask):
        normalized_features[:, zero_var_mask] = 0.0

    if not np.all(np.isfinite(normalized_features)):
        raise RuntimeError("Normalization produced non-finite values!")

    return normalized_features, col_means, col_stds
