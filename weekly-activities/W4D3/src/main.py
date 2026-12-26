"""W4D3 orchestrator: Serialization verification, holdout evaluation, and LangChain/ChromaDB RAG."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
from sklearn.model_selection import train_test_split

from src.model_evaluation import (
    evaluate_tuned_model_on_holdout,
    save_confusion_matrix_plot,
    write_model_performance_md,
)
from src.rag_pipeline import run_rag_smoke_test
from src.serialization_demo import (
    _ensure_w2d5_importable,
    demonstrate_serialization,
    load_w4d2_tuned_model,
    resolve_sibling_paths,
)


def default_base_dir() -> Path:
    """Resolve W4D3 activity root cleanly."""
    return Path(__file__).resolve().parent.parent


def run_w4d3(
    base_dir: Optional[Path] = None,
    use_ollama_if_available: bool = True,
) -> Dict[str, Any]:
    """Run W4D3 serialization audit, holdout evaluation, and LangChain+ChromaDB+Ollama RAG smoke test."""
    root = Path(base_dir) if base_dir is not None else default_base_dir()
    siblings = resolve_sibling_paths()

    w2d5_root, target_col, load_titanic_dataset = _ensure_w2d5_importable(siblings["w2d5"])
    raw_df = load_titanic_dataset(w2d5_root / "data" / "raw" / "titanic.csv")
    tuned_model = load_w4d2_tuned_model(siblings["w4d2"], siblings["w2d5"])
    source_model_path = siblings["w4d2"] / "models" / "tuned_model.pkl"

    # Keep exact 80/20 split; evaluate serialization parity & holdout metrics strictly on untouched test_df
    _, test_df = train_test_split(
        raw_df,
        test_size=0.2,
        random_state=42,
        stratify=raw_df[target_col],
    )
    X_test_raw = test_df.drop(columns=[target_col]).copy()

    processed_dir = root / "data" / "processed"
    docs_dir = root / "docs"
    processed_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)

    serial_result = demonstrate_serialization(
        model=tuned_model,
        sample_X=X_test_raw,
        work_dir=processed_dir / "serialization_demo",
        source_model_path=source_model_path,
    )

    eval_result = evaluate_tuned_model_on_holdout(
        raw_df=raw_df,
        tuned_pipeline=tuned_model,
        target_col=target_col,
        test_size=0.2,
        random_state=42,
    )

    cm_plot_path = save_confusion_matrix_plot(eval_result, docs_dir / "confusion_matrix.png")
    results_csv_df = pd.read_csv(siblings["w4d2"] / "models" / "results.csv")
    perf_md_path = write_model_performance_md(
        eval_result=eval_result,
        serial_result=serial_result,
        results_csv_df=results_csv_df,
        dest_path=docs_dir / "model_performance.md",
    )

    # W4D3 RAG pipeline over real metric/model evaluation markdown corpus (no W4D4 metadata filters/multi-query)
    corpus_paths = [
        docs_dir / "rag_metrics_reference.md",
        docs_dir / "model_performance.md",
        siblings["w4d2"] / "models" / "model_card.md",
    ]
    rag_result = run_rag_smoke_test(
        corpus_paths=corpus_paths,
        persist_dir=processed_dir / "chroma_db",
        ollama_model="llama3.2:latest",
        use_ollama_if_available=use_ollama_if_available,
    )

    summary = {
        "serialization": serial_result,
        "holdout_evaluation": eval_result,
        "rag_smoke_test": rag_result,
        "artifacts": {
            "confusion_matrix_png": str(cm_plot_path),
            "model_performance_md": str(perf_md_path),
            "rag_metrics_reference_md": str(docs_dir / "rag_metrics_reference.md"),
            "chroma_persist_dir": rag_result["persist_directory"],
        },
    }
    (processed_dir / "w4d3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    """CLI entry point for W4D3."""
    summary = run_w4d3()
    s = summary["serialization"]
    e = summary["holdout_evaluation"]
    r = summary["rag_smoke_test"]

    print("=== W4D3 Model Serialization (joblib vs stdlib pickle) ===")
    print(f"W4D2 Source Format: {s['source_artifact']['detected_format']} ({s['source_artifact']['size_bytes']:,} bytes)")
    for row in s["comparisons"]:
        print(f"  {row['method']}: size={row['size_bytes']:,} B | preds_identical={row['preds_identical']} | max_prob_diff={row['max_prob_abs_diff']:.1e}")

    print("\n=== W4D3 Holdout Evaluation Metrics (n=179) ===")
    print(f"Metrics: {e['metrics']}")
    print(f"Confusion Matrix: {e['confusion_matrix']}")

    print("\n=== W4D3 RAG Smoke Test (LangChain + ChromaDB + Ollama) ===")
    print(f"Docs={r['documents_ingested']} | Chunks stored/reloaded={r['chunk_count_stored']}/{r['chunk_count_reloaded']}")
    for q in r["queries"]:
        print(f"  Q: {q['query']}")
        print(f"  Mode: {q['generation_mode']} | Sources: {q['retrieved_sources']} | Cosines: {q['cosine_similarities']}")
    return 0


if __name__ == "__main__":
    if __package__ is None or __package__ == "":
        sys.path.insert(0, str(default_base_dir()))
    raise SystemExit(main())
