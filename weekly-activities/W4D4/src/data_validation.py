"""Automated validation suite for W4D4 Enhancement Day 1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import nbformat
from nbclient import NotebookClient

from src.enhancement import Enhancement

DEFAULT_BASE_DIR = Path(__file__).resolve().parent.parent


def _run_check(name: str, fn: Callable[[], str]) -> Tuple[str, bool, str]:
    try:
        return name, True, fn()
    except Exception as exc:
        return name, False, f"{type(exc).__name__}: {exc}"


def validate_enhancement_interface() -> str:
    enh = Enhancement(model_path="models/tuned_model.pkl")
    ev = enh.evaluate()
    if ev["model_loaded"] is not True or ev["status"] != "day1_skeleton_ready_todos_pending":
        raise AssertionError(f"Unexpected evaluate() status: {ev}")
    if len(ev["todos_pending"]) < 2:
        raise AssertionError("Expected explicit pending Subtask TODOs in evaluate().")
    return f"loaded={ev['model_class']} ({ev['final_estimator']}), todos={len(ev['todos_pending'])}"


def validate_summary_json(base_dir: Path) -> str:
    data = json.loads((base_dir / "data" / "processed" / "w4d4_summary.json").read_text(encoding="utf-8"))
    if data["tabular_compatibility"]["n_records"] != 5:
        raise AssertionError("Expected 5 tabular predictions.")
    fq = data["rag_filtered_query"]
    if not fq["retrieved_week_ids"] or any(w != "W4D2" for w in fq["retrieved_week_ids"]):
        raise AssertionError(f"Metadata filter week_id=W4D2 failed: {fq['retrieved_week_ids']}")
    if not data["rag_filter_fallback_query"]["filter_fallback_applied"]:
        raise AssertionError("Expected empty metadata filter fallback flag=True.")
    return (
        f"chunks={data['rag_day1_chunks_indexed']}, filtered_weeks={fq['retrieved_week_ids']}, "
        f"fallback_ok=True, w4d3_compat_chunks={data['w4d3_backward_compatibility']['chunks_reloaded']}"
    )


def validate_architecture_doc(base_dir: Path) -> str:
    doc = (base_dir / "docs" / "day1_architecture.md").read_text(encoding="utf-8")
    for token in ("week_id", "TODO", "metadata_filter", "generate_multi_queries"):
        if token not in doc:
            raise AssertionError(f"Missing expected token '{token}' in day1_architecture.md")
    return f"bytes={len(doc)}, lines={len(doc.splitlines())}"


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
        ("Enhancement Class Contract & TODOs", validate_enhancement_interface),
        ("W4D4 Summary JSON (Model, Filter, Multi-Query, W4D3 Compat)", lambda: validate_summary_json(root)),
        ("Day 1 Architecture Doc", lambda: validate_architecture_doc(root)),
        ("Notebook Integrity", lambda: validate_notebook(root / "notebooks" / "enhancement_day1_skeleton.ipynb", execute=execute_notebook)),
    ]
    print("=" * 72)
    print("RUNNING W4D4 AUTOMATED VALIDATION SUITE")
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
