"""End-to-end W8D2 experiment runner: immutable Baseline -> dev-only sweep -> Optimized Ragas comparison."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from W8D2.src.corpus_builder import (
    DEFAULT_EVAL_DIR,
    DEFAULT_RAW_DIR,
    W8D2_ROOT,
    ensure_corpus_and_datasets,
    verify_dev_eval_disjointness,
)
from W8D2.src.optimizer import run_dev_calibration_sweep
from W8D2.src.rag_pipeline import ChromaRAGRunner, RAGConfig, unload_ollama_model
from W8D2.src.ragas_evaluator import DEFAULT_JUDGE_MODEL, evaluate_records_with_ragas
from W8D2.src.reporting import (
    build_comparison_summary,
    generate_comparison_plots,
    write_technical_report,
)


def run_single_ragas_experiment(
    config: RAGConfig,
    raw_dir: Path,
    eval_items: list[dict[str, Any]],
    judge_model: str = DEFAULT_JUDGE_MODEL,
) -> dict[str, Any]:
    """Run indexing, sequential QA generation, and Ragas 0.4.4 evaluation cleanly for one configuration."""
    runner = ChromaRAGRunner(
        config=config,
        raw_dir=raw_dir,
        persist_dir=None,
        collection_name=f"w8d2_{config.name}",
    )
    try:
        print(f"[W8D2] Indexing corpus with config={config.name} (c={config.chunk_size}, k={config.top_k})...", flush=True)
        index_stats = runner.build_index()
        print(f"[W8D2] Indexed {index_stats['chunk_count']} chunks in {index_stats['indexing_ms']} ms; running sequential QA...", flush=True)
        t_qa = time.perf_counter()
        qa_records = runner.run_qa_batch(eval_items)
        qa_elapsed_s = round(time.perf_counter() - t_qa, 2)
        print(f"[W8D2] Completed {len(qa_records)} QA responses in {qa_elapsed_s}s; unloading generator...", flush=True)
        unload_ollama_model(config.generation_model, config.ollama_url)
    finally:
        runner.close()

    print(f"[W8D2] Running Ragas 0.4.4 judge ({judge_model}, max_workers=1)...", flush=True)
    ragas_result = evaluate_records_with_ragas(
        records=qa_records,
        judge_model=judge_model,
        embed_model=config.embed_model,
        ollama_url=config.ollama_url,
        max_workers=1,
        timeout_s=180,
    )
    unload_ollama_model(judge_model, config.ollama_url)
    print(f"[W8D2] Finished {config.name} Ragas in {ragas_result['eval_elapsed_s']}s: {ragas_result['metrics']}", flush=True)
    return {
        "config": {
            "name": config.name,
            "chunk_size": config.chunk_size,
            "chunk_overlap": config.chunk_overlap,
            "top_k": config.top_k,
            "chunk_count": index_stats["chunk_count"],
            "duplicates_skipped": index_stats["duplicates_skipped"],
            "embed_model": config.embed_model,
            "generation_model": config.generation_model,
            "judge_model": judge_model,
        },
        "index_stats": index_stats,
        "timing": {
            "indexing_ms": index_stats["indexing_ms"],
            "qa_elapsed_s": qa_elapsed_s,
            "ragas_eval_s": ragas_result["eval_elapsed_s"],
        },
        "qa_records": qa_records,
        "ragas": ragas_result,
    }


def run_w8d2_pipeline() -> dict[str, Any]:
    """Execute the complete reproducible W8D2 Baseline -> Dev Sweep -> Optimized experiment."""
    corpus_info = ensure_corpus_and_datasets(DEFAULT_RAW_DIR, DEFAULT_EVAL_DIR)
    dev_items = json.loads((DEFAULT_EVAL_DIR / "dev_calibration_qa.json").read_text(encoding="utf-8"))
    eval_items = json.loads((DEFAULT_EVAL_DIR / "ragas_eval_10qa.json").read_text(encoding="utf-8"))
    verify_dev_eval_disjointness(dev_items, eval_items)

    processed_dir = W8D2_ROOT / "data" / "processed"
    reports_dir = W8D2_ROOT / "reports"
    processed_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Immutable Baseline (coarse chunking + broad top_k=5)
    baseline_cfg = RAGConfig(name="baseline_coarse", chunk_size=1400, chunk_overlap=50, top_k=5)
    baseline_report = run_single_ragas_experiment(baseline_cfg, DEFAULT_RAW_DIR, eval_items)
    baseline_path = processed_dir / "baseline_ragas_results.json"
    baseline_path.write_text(json.dumps(baseline_report, indent=2), encoding="utf-8")

    # 2. Leak-Free Optimization Sweep strictly on 5-question dev split
    sweep_report = run_dev_calibration_sweep(
        raw_dir=DEFAULT_RAW_DIR,
        dev_items=dev_items,
        eval_items=eval_items,
        embed_model=baseline_cfg.embed_model,
        ollama_url=baseline_cfg.ollama_url,
    )
    sweep_path = processed_dir / "optimization_sweep_dev.json"
    sweep_path.write_text(json.dumps(sweep_report, indent=2), encoding="utf-8")

    win = sweep_report["selected_config"]
    optimized_cfg = RAGConfig(
        name=f"optimized_{win['candidate']}",
        chunk_size=int(win["chunk_size"]),
        chunk_overlap=int(win["chunk_overlap"]),
        top_k=int(win["top_k"]),
    )

    # 3. Re-evaluate identical 10 held-out questions under Optimized configuration
    optimized_report = run_single_ragas_experiment(optimized_cfg, DEFAULT_RAW_DIR, eval_items)
    optimized_path = processed_dir / "optimized_ragas_results.json"
    optimized_path.write_text(json.dumps(optimized_report, indent=2), encoding="utf-8")

    # 4. Comparison summary, plots, and technical report
    summary = build_comparison_summary(baseline_report, optimized_report, sweep_report)
    summary["corpus"] = corpus_info
    summary_path = processed_dir / "w8d2_comparison_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    plots = generate_comparison_plots(
        summary=summary,
        baseline_per_q=baseline_report["ragas"]["per_question"],
        optimized_per_q=optimized_report["ragas"]["per_question"],
        reports_dir=reports_dir,
    )
    report_path = write_technical_report(summary, reports_dir / "w8d2_ragas_evaluation_report.md")

    return {
        "baseline_metrics": summary["baseline_metrics"],
        "optimized_metrics": summary["optimized_metrics"],
        "metric_deltas": summary["metric_deltas"],
        "lowest_metric": summary["lowest_metric_targeted"],
        "selected_config": win,
        "plots": plots,
        "report": str(report_path),
    }


if __name__ == "__main__":
    output = run_w8d2_pipeline()
    print(json.dumps(output, indent=2))
