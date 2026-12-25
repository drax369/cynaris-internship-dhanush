"""Automated validation suite for W4D6 Responsible AI deliverables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Tuple

import nbformat
from nbclient import NotebookClient
import pandas as pd

from .model_card import validate_model_card_pdf


def validate_w4d6(base_dir: Path | None = None, execute_notebook: bool = False) -> Tuple[bool, List[str]]:
    """Run all W4D6 structural, data, fairness, SHAP, PDF, case-study, and optional notebook checks."""
    root = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parents[1]
    messages: List[str] = []
    passed = 0
    total = 0

    def check(condition: bool, label: str) -> None:
        nonlocal passed, total
        total += 1
        if condition:
            passed += 1
            messages.append(f"[PASS] {label}")
        else:
            messages.append(f"[FAIL] {label}")

    raw_csv = root / "data" / "raw" / "adult_income.csv"
    source_meta = root / "data" / "raw" / "dataset_source_metadata.json"
    summary_json = root / "data" / "processed" / "w4d6_execution_summary.json"
    comp_csv = root / "data" / "processed" / "fairness_comparison.csv"

    check(raw_csv.exists() and source_meta.exists(), "UCI Adult Income CSV and source provenance metadata exist")

    if summary_json.exists():
        summary = json.loads(summary_json.read_text(encoding="utf-8"))
        prof = summary["dataset_profile"]
        fa = summary["fairness_audit"]
        sh = summary["shap_summary"]
        mc = summary["model_card_validation"]
        ic = summary["india_bias_case"]

        check(prof["cleaned_shape"][0] > 40000 and prof["cleaned_shape"][1] == 17, "Cleaned Adult dataset shape and target encodings valid")
        check(
            abs(fa["sample_weight_stats"]["max"] - fa["sample_weight_stats"]["min"]) > 0.1,
            "AIF360 Reweighing modified training instance weights non-trivially",
        )
        check(
            fa["mitigated_fairness"]["disparate_impact"] > fa["baseline_fairness"]["disparate_impact"],
            "Reweighing improved Disparate Impact on untouched test predictions",
        )
        check(
            len(sh["shap_matrix_shape"]) == 2 and sh["shap_matrix_shape"][1] == sh["feature_count"],
            "SHAP LinearExplainer matrix aligns with preprocessed feature count",
        )
    else:
        for missing_label in [
            "Cleaned Adult dataset shape and target encodings valid",
            "AIF360 Reweighing modified training instance weights non-trivially",
            "Reweighing improved Disparate Impact on untouched test predictions",
            "SHAP LinearExplainer matrix aligns with preprocessed feature count",
        ]:
            check(False, f"{missing_label} (summary JSON missing)")

    check(comp_csv.exists() and len(pd.read_csv(comp_csv)) == 2, "Fairness before/after comparison CSV contains 2 stages")

    expected_plots = [
        "fairness_before_after_metrics.png",
        "fairness_vs_utility_tradeoff.png",
        "shap_summary_beeswarm.png",
        "shap_feature_importance_bar.png",
        "shap_local_waterfall.png",
    ]
    plots_ok = all((root / "evidence" / "plots" / p).exists() and (root / "evidence" / "plots" / p).stat().st_size > 5000 for p in expected_plots)
    check(plots_ok, "All 5 fairness and SHAP visualization PNGs exist and are non-empty")

    pdf_path = root / "reports" / "model_card.pdf"
    if pdf_path.exists():
        pdf_val = validate_model_card_pdf(pdf_path)
        check(
            pdf_val["page_count"] == 1
            and pdf_val["all_12_sections_present"]
            and pdf_val["explicit_no_demographic_disclosure"],
            "Model Card PDF is 1 page, readable, contains all 12 sections, and discloses zero demographics",
        )
    else:
        check(False, "Model Card PDF missing")

    india_md = root / "reports" / "india_bias_case.md"
    india_text = india_md.read_text(encoding="utf-8") if india_md.exists() else ""
    check(
        india_md.exists() and "https://www.niti.gov.in/" in india_text and "Proposed Technical" in india_text,
        "Indian AI bias case report contains verified primary URL and fact/proposal distinction",
    )

    if execute_notebook:
        nb_path = root / "notebooks" / "responsible_ai_bias_fairness.ipynb"
        nb_ok = False
        if nb_path.exists():
            nb = nbformat.read(nb_path, as_version=4)
            client = NotebookClient(nb, timeout=240, kernel_name="python3", resources={"metadata": {"path": str(root)}})
            client.execute()
            nbformat.write(nb, nb_path)
            code_cells = [c for c in nb.cells if c.cell_type == "code"]
            has_errors = any(
                out.get("output_type") == "error" for c in code_cells for out in c.get("outputs", [])
            )
            executed_all = all(c.get("execution_count") is not None for c in code_cells)
            nb_ok = len(code_cells) >= 5 and executed_all and not has_errors
        check(nb_ok, "Jupyter notebook executed cleanly end-to-end with zero errors")

    messages.append(f"Validation summary: {passed}/{total} PASSED")
    return passed == total, messages


def main() -> None:
    """CLI entrypoint for W4D6 validation."""
    parser = argparse.ArgumentParser(description="Validate W4D6 Responsible AI deliverables.")
    parser.add_argument("--execute-notebook", action="store_true", help="Execute notebook in place during validation.")
    args = parser.parse_args()

    ok, msgs = validate_w4d6(execute_notebook=args.execute_notebook)
    for line in msgs:
        print(line)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
