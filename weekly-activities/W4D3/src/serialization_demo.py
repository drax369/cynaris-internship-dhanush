"""W4D3 Section 2: Model persistence & verification with joblib vs pickle."""

from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline


SECURITY_WARNING = (
    "SECURITY NOTICE: Never deserialize untrusted .pkl or .joblib files. "
    "Both pickle and joblib rely on Python's pickle VM, which can execute arbitrary "
    "code via __reduce__ opcodes during loading. Only load artifacts produced inside "
    "verified, integrity-checked environments."
)


def resolve_sibling_paths() -> Dict[str, Path]:
    """Locate sibling read-only W2D5, W4D1, and W4D2 directories."""
    wa_root = Path(__file__).resolve().parents[2]
    return {
        "w2d5": wa_root / "W2D5",
        "w4d1": wa_root / "W4D1",
        "w4d2": wa_root / "W4D2",
    }


def _ensure_w2d5_importable(w2d5_dir: Path | None = None):
    w2d5_root = Path(w2d5_dir) if w2d5_dir is not None else resolve_sibling_paths()["w2d5"]
    if str(w2d5_root) not in sys.path:
        sys.path.insert(0, str(w2d5_root))
    from preprocessing.pipeline import TARGET_COLUMN, load_titanic_dataset

    return w2d5_root, TARGET_COLUMN, load_titanic_dataset


def inspect_binary_format(file_path: Path) -> Dict[str, Any]:
    """Inspect file size and header magic bytes to confirm actual serialization format."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    header = path.read_bytes()[:16]
    if header.startswith(b"\x80"):
        protocol = int(header[1]) if len(header) > 1 else None
        fmt = f"pickle protocol {protocol} (written by joblib.dump uncompressed)"
    elif header.startswith(b"\x1f\x8b"):
        fmt = "gzip-compressed stream"
    elif header.startswith(b"\x78"):
        fmt = "zlib-compressed stream"
    else:
        fmt = "custom binary / non-standard header"
    return {
        "path": str(path),
        "size_bytes": int(path.stat().st_size),
        "header_hex": header.hex(),
        "detected_format": fmt,
    }


def load_w4d2_tuned_model(w4d2_dir: Path | None = None, w2d5_dir: Path | None = None) -> Pipeline:
    """Load the approved W4D2 tuned_model.pkl pipeline without mutating W4D2."""
    _ensure_w2d5_importable(w2d5_dir)
    w4d2_root = Path(w4d2_dir) if w4d2_dir is not None else resolve_sibling_paths()["w4d2"]
    model_path = w4d2_root / "models" / "tuned_model.pkl"
    if not model_path.exists():
        raise FileNotFoundError(f"Expected W4D2 tuned_model.pkl at {model_path}")
    model = joblib.load(model_path)
    if not isinstance(model, Pipeline):
        raise TypeError(f"Expected sklearn Pipeline, got {type(model)}")
    return model


def demonstrate_serialization(
    model: Pipeline,
    sample_X: pd.DataFrame,
    work_dir: Path,
    source_model_path: Path,
) -> Dict[str, Any]:
    """Compare joblib (uncompressed & compressed) vs stdlib pickle with strict prediction parity."""
    work_dir.mkdir(parents=True, exist_ok=True)
    source_info = inspect_binary_format(source_model_path)

    base_preds = model.predict(sample_X)
    base_probs = model.predict_proba(sample_X)

    joblib_path = work_dir / "demo_model_joblib.joblib"
    joblib_comp_path = work_dir / "demo_model_joblib_compressed.joblib"
    pickle_path = work_dir / "demo_model_stdlib.pkl"

    # 1. joblib uncompressed
    t0 = time.perf_counter()
    joblib.dump(model, joblib_path, compress=0)
    t_jb_save = time.perf_counter() - t0
    t0 = time.perf_counter()
    m_jb = joblib.load(joblib_path)
    t_jb_load = time.perf_counter() - t0

    # 2. joblib zlib compress=3
    t0 = time.perf_counter()
    joblib.dump(model, joblib_comp_path, compress=3)
    t_jbc_save = time.perf_counter() - t0
    t0 = time.perf_counter()
    m_jbc = joblib.load(joblib_comp_path)
    t_jbc_load = time.perf_counter() - t0

    # 3. standard library pickle (protocol HIGHEST_PROTOCOL)
    t0 = time.perf_counter()
    with pickle_path.open("wb") as fh:
        pickle.dump(model, fh, protocol=pickle.HIGHEST_PROTOCOL)
    t_pk_save = time.perf_counter() - t0
    t0 = time.perf_counter()
    with pickle_path.open("rb") as fh:
        m_pk = pickle.load(fh)
    t_pk_load = time.perf_counter() - t0

    parity = {}
    for label, loaded_model in [("joblib", m_jb), ("joblib_compress3", m_jbc), ("stdlib_pickle", m_pk)]:
        p = loaded_model.predict(sample_X)
        pr = loaded_model.predict_proba(sample_X)
        preds_match = bool(np.array_equal(base_preds, p))
        probs_match = bool(np.allclose(base_probs, pr, atol=1e-12))
        max_abs_diff = float(np.max(np.abs(base_probs - pr)))
        if not (preds_match and probs_match):
            raise AssertionError(f"Serialization prediction mismatch for {label}")
        parity[label] = {
            "preds_identical": preds_match,
            "probs_close": probs_match,
            "max_prob_abs_diff": max_abs_diff,
        }

    comparisons = [
        {
            "method": "joblib (compress=0)",
            "size_bytes": int(joblib_path.stat().st_size),
            "save_sec": round(t_jb_save, 4),
            "load_sec": round(t_jb_load, 4),
            **parity["joblib"],
        },
        {
            "method": "joblib (compress=3)",
            "size_bytes": int(joblib_comp_path.stat().st_size),
            "save_sec": round(t_jbc_save, 4),
            "load_sec": round(t_jbc_load, 4),
            **parity["joblib_compress3"],
        },
        {
            "method": "stdlib pickle (HIGHEST_PROTOCOL)",
            "size_bytes": int(pickle_path.stat().st_size),
            "save_sec": round(t_pk_save, 4),
            "load_sec": round(t_pk_load, 4),
            **parity["stdlib_pickle"],
        },
    ]

    for tmp_file in (joblib_path, joblib_comp_path, pickle_path):
        tmp_file.unlink(missing_ok=True)

    return {
        "source_artifact": source_info,
        "comparisons": comparisons,
        "security_note": SECURITY_WARNING,
    }
