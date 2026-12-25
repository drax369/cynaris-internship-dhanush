"""W4D4 orchestrator & Day 1 smoke test verifying model load, metadata filtering, multi-query, & W4D3 compat."""

from __future__ import annotations

import gc
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from src.enhancement import Enhancement, _resolve_repo_paths, load_w4d3_rag_module


def default_base_dir() -> Path:
    """Resolve W4D4 activity root."""
    return Path(__file__).resolve().parent.parent


def run_w4d4_smoke_test(
    base_dir: Optional[Path] = None,
    use_ollama_if_available: bool = True,
) -> Dict[str, Any]:
    """Run Day 1 Enhancement smoke test + W4D3 compatibility verification without leaving temp DBs behind."""
    root = Path(base_dir) if base_dir is not None else default_base_dir()
    paths = _resolve_repo_paths()

    # 1. Smoke test: instantiate Enhancement -> load W4D2 tuned_model.pkl
    enh = Enhancement(model_path="models/tuned_model.pkl")

    # 2. Backward compatibility: tabular inference on raw Titanic rows
    raw_csv = paths["w2d5"] / "data" / "raw" / "titanic.csv"
    sample_df = pd.read_csv(raw_csv).head(5)
    tabular_out = enh.run(sample_df)

    # 3. Day 1 metadata filtering + multi-query retrieval inside a temporary ChromaDB dir (clean repo)
    with tempfile.TemporaryDirectory(prefix="w4d4_chroma_", ignore_cleanup_errors=True) as tmp_chroma:
        chunk_count = enh.initialize_rag_index(persist_dir=Path(tmp_chroma))
        rag_filtered = enh.run(
            "What baseline ROC-AUC did W3D4 and W4D2 achieve?",
            metadata_filter={"week_id": "W4D2"},
            top_k=3,
            use_ollama_if_available=use_ollama_if_available,
        )
        rag_fallback = enh.run(
            "Why choose ROC-AUC instead of accuracy alone?",
            metadata_filter={"week_id": "NONEXISTENT_WEEK"},
            top_k=2,
            use_ollama_if_available=use_ollama_if_available,
        )
        eval_report = enh.evaluate()
        enh.close_rag_index()
        gc.collect()

    # 4. Verify W4D3 existing baseline RAG still works untouched in isolated temp dir
    w4d3_rag = load_w4d3_rag_module()

    with tempfile.TemporaryDirectory(prefix="w4d3_compat_", ignore_cleanup_errors=True) as tmp_w4d3:
        w4d3_compat = w4d3_rag.run_rag_smoke_test(
            corpus_paths=[paths["w4d3"] / "docs" / "rag_metrics_reference.md"],
            persist_dir=Path(tmp_w4d3),
            use_ollama_if_available=False,
        )
        gc.collect()

    summary = {
        "model_class": type(enh.model).__name__,
        "final_estimator": type(enh.model.named_steps["classifier"]).__name__,
        "resolved_model_path": enh.model_path,
        "day1_message": "W4D4 Day 1 Enhancement skeleton loaded model and RAG foundation successfully.",
        "tabular_compatibility": tabular_out,
        "rag_day1_chunks_indexed": chunk_count,
        "rag_filtered_query": rag_filtered,
        "rag_filter_fallback_query": rag_fallback,
        "evaluate_status": eval_report,
        "w4d3_backward_compatibility": {
            "chunks_reloaded": w4d3_compat["chunk_count_reloaded"],
            "query_count": len(w4d3_compat["queries"]),
        },
    }

    processed_dir = root / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    (processed_dir / "w4d4_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    """CLI entry point reproducing starter-code smoke test + Day 1 foundation checks."""
    summary = run_w4d4_smoke_test()
    print("=== W4D4 Enhancement Day 1 Smoke Test ===")
    print(f"Loaded model class: {summary['model_class']} ({summary['final_estimator']})")
    print(summary["day1_message"])
    print(f"Tabular raw-df compatibility: n={summary['tabular_compatibility']['n_records']} -> preds={summary['tabular_compatibility']['predictions']}")
    print(f"Day 1 RAG chunks indexed with metadata: {summary['rag_day1_chunks_indexed']}")
    print(f"Filtered query sources: {summary['rag_filtered_query']['retrieved_sources']} | week_ids: {summary['rag_filtered_query']['retrieved_week_ids']}")
    print(f"Multi-query mode: {summary['rag_filtered_query']['query_generation_mode']} | queries={len(summary['rag_filtered_query']['multi_queries'])}")
    print(f"Fallback on empty filter worked: {summary['rag_filter_fallback_query']['filter_fallback_applied']}")
    print(f"W4D3 compatibility chunks reloaded: {summary['w4d3_backward_compatibility']['chunks_reloaded']}")
    print(f"Pending TODOs: {summary['evaluate_status']['todos_pending']}")
    return 0


if __name__ == "__main__":
    if __package__ is None or __package__ == "":
        sys.path.insert(0, str(default_base_dir()))
    raise SystemExit(main())
