"""Automated Week 8 (W8D1-W8D3) code quality, data, secret hygiene, and doc validator."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

W8D4_ROOT = Path(__file__).resolve().parent.parent
WEEKLY_ACTIVITIES_ROOT = W8D4_ROOT.parent

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openai_key", re.compile(r"sk-[A-Za-z0-9]{20,}")),
    ("github_pat", re.compile(r"ghp_[A-Za-z0-9]{20,}")),
    ("aws_key", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("hardcoded_secret_assign", re.compile(r"(?i)(?:api_key|secret_key|password)\s*=\s*['\"][A-Za-z0-9_\-]{12,}['\"]")),
)


def scan_for_secrets(day_dirs: list[Path]) -> list[dict[str, Any]]:
    """Scan .py, .yml, .yaml, .toml, and .md files for accidental credentials."""
    findings: list[dict[str, Any]] = []
    exts = {".py", ".yml", ".yaml", ".toml", ".md"}
    for day_dir in day_dirs:
        for path in day_dir.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in exts:
                continue
            if any(part in {"__pycache__", ".pytest_cache", ".ruff_cache"} for part in path.parts):
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            for label, pattern in SECRET_PATTERNS:
                if pattern.search(text):
                    findings.append({"file": str(path), "pattern": label})
    return findings


def validate_w8_processed_artifacts(activities_root: Path | None = None) -> dict[str, Any]:
    """Verify preserved W8D1, W8D2, and W8D3 processed JSON invariants and zero leakage."""
    root = Path(activities_root or WEEKLY_ACTIVITIES_ROOT)

    w8d1_json = json.loads((root / "W8D1" / "data" / "processed" / "w8d1_monitoring_report.json").read_text(encoding="utf-8"))
    assert "metrics" in w8d1_json and len(w8d1_json["queries"]) == 4

    w8d2_dev = json.loads((root / "W8D2" / "data" / "eval" / "dev_calibration_qa.json").read_text(encoding="utf-8"))
    w8d2_eval = json.loads((root / "W8D2" / "data" / "eval" / "ragas_eval_10qa.json").read_text(encoding="utf-8"))
    dev_qs = {" ".join(x["question"].lower().split()) for x in w8d2_dev}
    eval_qs = {" ".join(x["question"].lower().split()) for x in w8d2_eval}
    assert len(w8d2_dev) == 5 and len(w8d2_eval) == 10
    assert not (dev_qs & eval_qs), "W8D2 dev/eval leakage detected"

    w8d2_sum = json.loads((root / "W8D2" / "data" / "processed" / "w8d2_comparison_summary.json").read_text(encoding="utf-8"))
    assert w8d2_sum["dev_sweep_summary"]["eval_split_touched"] is False
    assert w8d2_sum["baseline_nan_counts"]["answer_relevancy"] == 1

    w8d3_sum = json.loads((root / "W8D3" / "data" / "processed" / "w8d3_comparison_summary.json").read_text(encoding="utf-8"))
    assert w8d3_sum["index_status"]["indexed_pdf_count"] == 5
    assert w8d3_sum["bm25"]["questions_evaluated"] == 10
    assert w8d3_sum["dense"]["questions_evaluated"] == 10

    return {
        "w8d1_queries_verified": len(w8d1_json["queries"]),
        "w8d2_disjoint_verified": True,
        "w8d2_baseline_nan_preserved": w8d2_sum["baseline_nan_counts"]["answer_relevancy"],
        "w8d3_bm25_mrr": w8d3_sum["bm25"]["mrr"],
        "w8d3_dense_mrr": w8d3_sum["dense"]["mrr"],
    }


def validate_documentation_completeness(activities_root: Path | None = None) -> dict[str, list[str]]:
    """Confirm README, SELF_REVIEW, requirements, reports, and evidence exist for W8D1-W8D3."""
    root = Path(activities_root or WEEKLY_ACTIVITIES_ROOT)
    missing: dict[str, list[str]] = {}
    expected = {
        "W8D1": ["README.md", "SELF_REVIEW.md", "requirements-docker.txt", "Dockerfile", "reports/w8d1_production_rag_report.md"],
        "W8D2": ["README.md", "SELF_REVIEW.md", "requirements.txt", "reports/w8d2_ragas_evaluation_report.md"],
        "W8D3": ["README.md", "SELF_REVIEW.md", "requirements.txt", "Dockerfile", "railway.toml", "reports/w8d3_evaluation_report.md"],
    }
    for day, rels in expected.items():
        day_missing = [r for r in rels if not (root / day / r).exists()]
        if day_missing:
            missing[day] = day_missing
    return missing


def run_ruff_checks(activities_root: Path | None = None) -> dict[str, int]:
    """Run Ruff lint checks across W8D1, W8D2, W8D3, and W8D4 using each day's pyproject.toml."""
    root = Path(activities_root or WEEKLY_ACTIVITIES_ROOT)
    ruff_exe = Path(sys.executable).with_name("ruff.exe")
    if not ruff_exe.exists():
        ruff_exe = Path("ruff")
    outcomes: dict[str, int] = {}
    for day in ("W8D1", "W8D2", "W8D3", "W8D4"):
        target = root / day
        cfg = target / "pyproject.toml"
        proc = subprocess.run(
            [str(ruff_exe), "check", "--config", str(cfg), str(target)],
            capture_output=True,
            text=True,
            check=False,
        )
        outcomes[day] = proc.returncode
    return outcomes


def run_full_w8d4_audit(activities_root: Path | None = None) -> dict[str, Any]:
    """Execute complete W8D4 audit and return structured PASS/FAIL summary."""
    root = Path(activities_root or WEEKLY_ACTIVITIES_ROOT)
    secrets = scan_for_secrets([root / d for d in ("W8D1", "W8D2", "W8D3", "W8D4")])
    data_checks = validate_w8_processed_artifacts(root)
    doc_gaps = validate_documentation_completeness(root)
    ruff_codes = run_ruff_checks(root)
    all_ok = (len(secrets) == 0) and (len(doc_gaps) == 0) and all(code == 0 for code in ruff_codes.values())
    return {
        "overall_status": "PASS" if all_ok else "FAIL",
        "secret_findings": secrets,
        "data_invariants": data_checks,
        "missing_docs": doc_gaps,
        "ruff_exit_codes": ruff_codes,
    }


if __name__ == "__main__":
    print(json.dumps(run_full_w8d4_audit(), indent=2))
