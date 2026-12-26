"""Automated validation suite for W4D3."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import nbformat
import numpy as np
from langchain_chroma import Chroma
from nbclient import NotebookClient
from PIL import Image

from src.rag_pipeline import LocalDeterministicEmbeddings, release_chroma_client

DEFAULT_BASE_DIR = Path(__file__).resolve().parent.parent


def _run_check(name: str, fn: Callable[[], str]) -> Tuple[str, bool, str]:
    try:
        return name, True, fn()
    except Exception as exc:
        return name, False, f"{type(exc).__name__}: {exc}"


def validate_summary_json(base_dir: Path) -> str:
    data = json.loads((base_dir / "data" / "processed" / "w4d3_summary.json").read_text(encoding="utf-8"))
    for row in data["serialization"]["comparisons"]:
        if not (row["preds_identical"] and row["probs_close"]):
            raise AssertionError(f"Parity failure in {row['method']}")
    m = data["holdout_evaluation"]["metrics"]
    if abs(m["roc_auc"] - 0.83) > 1e-4:
        raise AssertionError(f"Expected W4D2 RF holdout roc_auc 0.8300, got {m['roc_auc']}")
    rag = data["rag_smoke_test"]
    if rag["chunk_count_reloaded"] != rag["chunk_count_stored"] or rag["chunk_count_reloaded"] == 0:
        raise AssertionError("Chroma persistence count mismatch.")
    return (
        f"parity=True (3 methods), holdout AUC={m['roc_auc']:.4f}, "
        f"RAG chunks={rag['chunk_count_reloaded']}"
    )


def validate_model_performance_md(base_dir: Path) -> str:
    text = (base_dir / "docs" / "model_performance.md").read_text(encoding="utf-8")
    for token in ("0.8300", "Accuracy", "Precision", "Recall", "ROC-AUC", "SECURITY NOTICE"):
        if token not in text:
            raise AssertionError(f"Missing expected section/metric '{token}' in model_performance.md")
    return f"bytes={len(text)}, lines={len(text.splitlines())}"


def validate_confusion_matrix_plot(base_dir: Path) -> str:
    plot_path = base_dir / "docs" / "confusion_matrix.png"
    with Image.open(plot_path) as img:
        img.verify()
    with Image.open(plot_path) as img:
        arr = np.asarray(img.convert("RGB"), dtype=float)
        if arr.size == 0 or float(arr.std()) <= 0.0:
            raise AssertionError(f"Blank confusion matrix image: {plot_path}")
        return f"{plot_path.name} ({img.width}x{img.height}, {plot_path.stat().st_size:,} bytes)"


def validate_chroma_store(base_dir: Path) -> str:
    persist_dir = base_dir / "data" / "processed" / "chroma_db"
    if not persist_dir.exists():
        raise FileNotFoundError(f"Missing ChromaDB directory: {persist_dir}")
    reloaded = Chroma(
        collection_name="w4d3_choose_right_metrics",
        embedding_function=LocalDeterministicEmbeddings(n_features=384),
        persist_directory=str(persist_dir),
    )
    cnt = int(reloaded._collection.count())
    docs = reloaded.similarity_search("ROC-AUC binary classification", k=2)
    release_chroma_client(reloaded)
    if cnt == 0 or len(docs) == 0:
        raise AssertionError("ChromaDB returned empty collection or zero retrieval hits.")
    return f"persisted_chunks={cnt}, sample_hits={len(docs)}"


def validate_notebook(nb_path: Path, execute: bool = False) -> str:
    nb = nbformat.read(nb_path, as_version=4)
    if execute:
        NotebookClient(nb, timeout=180, kernel_name="python3", resources={"metadata": {"path": str(nb_path.parent)}}).execute()
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    for idx, cell in enumerate(code_cells, start=1):
        if cell.get("execution_count") is None:
            raise AssertionError(f"Cell {idx} unexecuted.")
        for out in cell.get("outputs", []):
            if out.get("output_type") == "error":
                raise AssertionError(f"Cell {idx} error: {out.get('ename')}: {out.get('evalue')}")
    mode = "live executed" if execute else "saved outputs"
    return f"{len(nb.cells)} cells, {len(code_cells)} code cells, errors=0, mode={mode}"


def run_validation(base_dir: Optional[Path] = None, execute_notebook: bool = False) -> int:
    root = Path(base_dir) if base_dir is not None else DEFAULT_BASE_DIR
    checks: List[Tuple[str, Callable[[], str]]] = [
        ("W4D3 Summary JSON & Parity Checks", lambda: validate_summary_json(root)),
        ("Model Performance Report Markdown", lambda: validate_model_performance_md(root)),
        ("Plot: docs/confusion_matrix.png", lambda: validate_confusion_matrix_plot(root)),
        ("ChromaDB Persistence & Retrieval", lambda: validate_chroma_store(root)),
        ("Notebook Integrity", lambda: validate_notebook(root / "notebooks" / "serialization_metrics_and_rag.ipynb", execute=execute_notebook)),
    ]
    print("=" * 72)
    print("RUNNING W4D3 AUTOMATED VALIDATION SUITE")
    print("=" * 72)
    failed = 0
    for idx, (label, fn) in enumerate(checks, start=1):
        name, ok, detail = _run_check(label, fn)
        print(f"{'[PASSED]' if ok else '[FAILED]'} Test {idx}: {name}: {detail}")
        if not ok:
            failed += 1
    print("-" * 72)
    print(f"Total: {len(checks)} | Passed: {len(checks) - failed} | Failed: {failed}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute-notebook", action="store_true")
    args = parser.parse_args()
    raise SystemExit(run_validation(execute_notebook=args.execute_notebook))
