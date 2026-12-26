"""Unit and isolation tests for W8D2 LangChain + ChromaDB + Ragas evaluation pipeline."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from langchain_core.documents import Document

from W8D2.src.corpus_builder import (
    DEV_CALIBRATION_5_QA,
    RAGAS_EVAL_10_QA,
    ensure_corpus_and_datasets,
    verify_dev_eval_disjointness,
)
from W8D2.src.optimizer import run_dev_calibration_sweep
from W8D2.src.rag_pipeline import ChromaRAGRunner, RAGConfig, split_and_deduplicate
from W8D2.src.ragas_evaluator import summarize_ragas_dataframe
from W8D2.src.reporting import (
    build_comparison_summary,
    generate_comparison_plots,
    write_technical_report,
)


def test_corpus_builder_and_dev_eval_disjointness(tmp_path: Path) -> None:
    """Confirm 8 deterministic docs, 5 dev items, 10 eval items, and strict disjoint guard."""
    raw_dir = tmp_path / "raw"
    eval_dir = tmp_path / "eval"
    info = ensure_corpus_and_datasets(raw_dir=raw_dir, eval_dir=eval_dir)

    assert info["document_count"] == 8
    assert info["dev_count"] == 5
    assert info["eval_count"] == 10
    assert len(list(raw_dir.glob("*.md"))) == 8

    disjoint = verify_dev_eval_disjointness(DEV_CALIBRATION_5_QA, RAGAS_EVAL_10_QA)
    assert disjoint["disjoint"] is True
    assert disjoint["id_overlap"] == 0
    assert disjoint["question_overlap"] == 0

    leaked_eval = [dict(RAGAS_EVAL_10_QA[0], question=DEV_CALIBRATION_5_QA[0]["question"])]
    with pytest.raises(ValueError, match="leakage"):
        verify_dev_eval_disjointness(DEV_CALIBRATION_5_QA, leaked_eval)


def test_config_validation_dedup_and_offline_rag(
    tmp_path: Path,
    offline_embeddings: object,
    offline_llm: object,
) -> None:
    """Verify RAGConfig bounds, SHA-256 deduplication, and offline QA trace execution."""
    with pytest.raises(ValueError, match="chunk_size"):
        RAGConfig(name="bad", chunk_size=100, chunk_overlap=100, top_k=2)
    with pytest.raises(ValueError, match="top_k"):
        RAGConfig(name="bad_k", chunk_size=200, chunk_overlap=20, top_k=0)

    dup_docs = [
        Document(page_content="Exact identical text block repeated twice.", metadata={"doc_id": "d1", "source": "a.md"}),
        Document(page_content="Exact identical text block repeated twice.", metadata={"doc_id": "d2", "source": "b.md"}),
    ]
    chunks, chunk_ids, skipped = split_and_deduplicate(dup_docs, chunk_size=200, chunk_overlap=20)
    assert len(chunks) == 1
    assert len(chunk_ids) == 1
    assert skipped == 1

    raw_dir = tmp_path / "raw"
    ensure_corpus_and_datasets(raw_dir=raw_dir, eval_dir=tmp_path / "eval")
    runner = ChromaRAGRunner(
        config=RAGConfig(name="unit_test", chunk_size=520, chunk_overlap=80, top_k=3),
        raw_dir=raw_dir,
        persist_dir=tmp_path / "chroma_tmp",
        embeddings=offline_embeddings,  # type: ignore[arg-type]
        llm=offline_llm,
    )
    try:
        stats = runner.build_index()
        assert stats["document_count"] == 8
        assert stats["chunk_count"] > 8
        records = runner.run_qa_batch(RAGAS_EVAL_10_QA[:2])
        assert len(records) == 2
        assert len(records[0]["retrieved_contexts"]) == 3
        assert records[0]["response"].startswith("Grounded response")
    finally:
        runner.close()


def test_optimizer_never_reads_eval_questions(tmp_path: Path, offline_embeddings: object) -> None:
    """Confirm candidate selection is completely invariant to held-out eval question wording."""
    raw_dir = tmp_path / "raw"
    ensure_corpus_and_datasets(raw_dir=raw_dir, eval_dir=tmp_path / "eval")

    sweep_a = run_dev_calibration_sweep(
        raw_dir=raw_dir,
        dev_items=DEV_CALIBRATION_5_QA,
        eval_items=RAGAS_EVAL_10_QA,
        embed_model="offline",
        ollama_url="http://127.0.0.1:11434",
        embeddings=offline_embeddings,  # type: ignore[arg-type]
        candidates=(("cand_a", 1200, 50, 4), ("cand_b", 520, 80, 2)),
    )

    perturbed_eval = [
        {**item, "question": f"Completely unrelated eval question {idx}?", "target_doc": "none.md"}
        for idx, item in enumerate(RAGAS_EVAL_10_QA)
    ]
    sweep_b = run_dev_calibration_sweep(
        raw_dir=raw_dir,
        dev_items=DEV_CALIBRATION_5_QA,
        eval_items=perturbed_eval,
        embed_model="offline",
        ollama_url="http://127.0.0.1:11434",
        embeddings=offline_embeddings,  # type: ignore[arg-type]
        candidates=(("cand_a", 1200, 50, 4), ("cand_b", 520, 80, 2)),
    )
    assert sweep_a["eval_split_touched"] is False
    sel_a = {k: v for k, v in sweep_a["selected_config"].items() if k != "mean_retrieval_ms"}
    sel_b = {k: v for k, v in sweep_b["selected_config"].items() if k != "mean_retrieval_ms"}
    assert sel_a == sel_b


def test_ragas_dataframe_summary_handles_nans_honestly() -> None:
    """Verify summarize_ragas_dataframe preserves NaN counts and selects true lowest valid metric."""
    df = pd.DataFrame(
        [
            {"faithfulness": 0.9, "answer_relevancy": 0.85, "context_precision": 0.50, "context_recall": 1.0},
            {"faithfulness": 0.8, "answer_relevancy": float("nan"), "context_precision": 0.40, "context_recall": 0.9},
        ]
    )
    summary = summarize_ragas_dataframe(df)
    assert summary["metrics"]["context_precision"] == 0.45
    assert summary["metrics"]["answer_relevancy"] == 0.85
    assert summary["nan_counts"]["answer_relevancy"] == 1
    assert summary["lowest_metric"] == "context_precision"
    assert summary["lowest_score"] == 0.45


def test_comparison_summary_plots_and_report_in_tmp_path(tmp_path: Path) -> None:
    """Verify comparison report and 300-DPI plots render cleanly without touching live data."""
    per_q_base = [
        {"faithfulness": 0.8, "answer_relevancy": 0.82, "context_precision": 0.55, "context_recall": 0.9}
        for _ in range(10)
    ]
    per_q_opt = [
        {"faithfulness": 0.9, "answer_relevancy": 0.88, "context_precision": 0.95, "context_recall": 1.0}
        for _ in range(10)
    ]
    baseline = {
        "config": {
            "name": "base",
            "chunk_size": 1400,
            "chunk_overlap": 50,
            "top_k": 5,
            "chunk_count": 24,
            "embed_model": "nomic-embed-text",
            "generation_model": "llama3.2:3b",
            "judge_model": "qwen2.5:3b",
        },
        "timing": {"indexing_ms": 100.0, "qa_elapsed_s": 12.0, "ragas_eval_s": 80.0},
        "ragas": {
            "metrics": {"faithfulness": 0.8, "answer_relevancy": 0.82, "context_precision": 0.55, "context_recall": 0.9},
            "lowest_metric": "context_precision",
            "lowest_score": 0.55,
            "deterministic_retrieval": {"doc_precision_at_k": 0.4, "doc_recall_at_k": 1.0, "mrr": 0.9, "mean_context_chars": 4000.0},
        },
    }
    optimized = {
        "config": {
            "name": "opt",
            "chunk_size": 520,
            "chunk_overlap": 80,
            "top_k": 3,
            "chunk_count": 60,
            "embed_model": "nomic-embed-text",
            "generation_model": "llama3.2:3b",
            "judge_model": "qwen2.5:3b",
        },
        "timing": {"indexing_ms": 120.0, "qa_elapsed_s": 10.0, "ragas_eval_s": 75.0},
        "ragas": {
            "metrics": {"faithfulness": 0.9, "answer_relevancy": 0.88, "context_precision": 0.95, "context_recall": 1.0},
            "lowest_metric": "answer_relevancy",
            "lowest_score": 0.88,
            "deterministic_retrieval": {"doc_precision_at_k": 0.9, "doc_recall_at_k": 1.0, "mrr": 1.0, "mean_context_chars": 1400.0},
        },
    }
    sweep = {
        "eval_split_touched": False,
        "candidates": [
            {
                "candidate": "cand_opt",
                "chunk_size": 520,
                "chunk_overlap": 80,
                "top_k": 3,
                "chunk_count": 60,
                "doc_precision_at_k": 0.9,
                "keyword_recall": 1.0,
                "mrr": 1.0,
                "mean_context_chars": 1400.0,
                "objective_score": 0.945,
            }
        ],
        "selected_config": {"candidate": "cand_opt", "chunk_size": 520, "chunk_overlap": 80, "top_k": 3},
    }
    summary = build_comparison_summary(baseline, optimized, sweep)
    assert summary["lowest_score_delta"] == 0.4

    plots = generate_comparison_plots(summary, per_q_base, per_q_opt, tmp_path / "reports")
    assert len(plots) == 2
    for p in plots:
        assert Path(p).exists() and Path(p).stat().st_size > 1000

    rep = write_technical_report(summary, tmp_path / "reports" / "report.md")
    assert rep.exists() and "W8D2" in rep.read_text(encoding="utf-8")
