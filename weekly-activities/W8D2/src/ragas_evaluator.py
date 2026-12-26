"""Ragas 0.4.4 evaluation harness with sequential Ollama judge config and honest error tracking."""

from __future__ import annotations

import math
import os
import time
import warnings
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_ollama import ChatOllama, OllamaEmbeddings
from ragas import EvaluationDataset, RunConfig, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness

from W8D2.src.rag_pipeline import DEFAULT_EMBED_MODEL, DEFAULT_OLLAMA_URL

DEFAULT_JUDGE_MODEL = os.environ.get("W8D2_JUDGE_MODEL", "qwen2.5:3b")
RAGAS_METRIC_KEYS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")


def compute_deterministic_retrieval_diagnostics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute source-level Precision@k, Recall@k, and MRR independent of LLM judge calls."""
    if not records:
        return {"doc_precision_at_k": 0.0, "doc_recall_at_k": 0.0, "mrr": 0.0, "mean_context_chars": 0.0}

    prec_scores: list[float] = []
    rec_scores: list[float] = []
    rr_scores: list[float] = []
    ctx_chars: list[int] = []

    for row in records:
        target = row.get("target_doc", "")
        sources = row.get("retrieved_sources", [])
        contexts = row.get("retrieved_contexts", [])
        ctx_chars.append(sum(len(c) for c in contexts))
        if not sources:
            prec_scores.append(0.0)
            rec_scores.append(0.0)
            rr_scores.append(0.0)
            continue
        hits = [1.0 if s == target else 0.0 for s in sources]
        prec_scores.append(sum(hits) / len(sources))
        rec_scores.append(1.0 if any(h > 0 for h in hits) else 0.0)
        first_rank = next((idx for idx, h in enumerate(hits, start=1) if h > 0), None)
        rr_scores.append(1.0 / first_rank if first_rank is not None else 0.0)

    n = len(records)
    return {
        "doc_precision_at_k": round(sum(prec_scores) / n, 4),
        "doc_recall_at_k": round(sum(rec_scores) / n, 4),
        "mrr": round(sum(rr_scores) / n, 4),
        "mean_context_chars": round(sum(ctx_chars) / n, 1),
    }


def summarize_ragas_dataframe(df: Any) -> dict[str, Any]:
    """Aggregate Ragas scores and track any NaN/missing values without silent fabrication."""
    metric_means: dict[str, float | None] = {}
    nan_counts: dict[str, int] = {}

    for key in RAGAS_METRIC_KEYS:
        if key not in df.columns:
            metric_means[key] = None
            nan_counts[key] = len(df)
            continue
        raw_vals = df[key].tolist()
        valid = [float(v) for v in raw_vals if isinstance(v, (int, float)) and not math.isnan(float(v))]
        nan_counts[key] = len(raw_vals) - len(valid)
        metric_means[key] = round(sum(valid) / len(valid), 4) if valid else None

    valid_metrics = {k: v for k, v in metric_means.items() if v is not None}
    lowest_metric = min(valid_metrics, key=lambda k: valid_metrics[k]) if valid_metrics else None
    lowest_score = valid_metrics[lowest_metric] if lowest_metric is not None else None

    return {
        "metrics": metric_means,
        "nan_counts": nan_counts,
        "lowest_metric": lowest_metric,
        "lowest_score": lowest_score,
        "per_question": df.to_dict(orient="records"),
    }


def evaluate_records_with_ragas(
    records: list[dict[str, Any]],
    judge_model: str = DEFAULT_JUDGE_MODEL,
    embed_model: str = DEFAULT_EMBED_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    llm: Any | None = None,
    embeddings: Embeddings | None = None,
    max_workers: int = 1,
    timeout_s: int = 180,
) -> dict[str, Any]:
    """Run all 4 Ragas 0.4.4 metrics sequentially and record exact scores, timings, and warnings."""
    if not records:
        raise ValueError("Cannot run Ragas evaluation on an empty record list.")

    dataset_rows = [
        {
            "user_input": row["user_input"],
            "retrieved_contexts": row["retrieved_contexts"],
            "response": row["response"],
            "reference": row["reference"],
        }
        for row in records
    ]
    eval_dataset = EvaluationDataset.from_list(dataset_rows)

    chat_judge = llm or ChatOllama(
        model=judge_model,
        base_url=ollama_url,
        temperature=0.0,
        format="json",
        num_ctx=4096,
        keep_alive="5m",
    )
    emb_judge = embeddings or OllamaEmbeddings(
        model=embed_model,
        base_url=ollama_url,
    )

    t0 = time.perf_counter()
    captured_messages: list[str] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        wrapped_llm = LangchainLLMWrapper(chat_judge)
        wrapped_emb = LangchainEmbeddingsWrapper(emb_judge)
        metrics = [
            Faithfulness(),
            AnswerRelevancy(),
            ContextPrecision(),
            ContextRecall(),
        ]
        result = evaluate(
            dataset=eval_dataset,
            metrics=metrics,
            llm=wrapped_llm,
            embeddings=wrapped_emb,
            run_config=RunConfig(max_workers=max_workers, timeout=timeout_s, max_retries=4),
            raise_exceptions=False,
            show_progress=False,
        )
        for item in caught:
            msg = f"{item.category.__name__}: {item.message}"
            if msg not in captured_messages:
                captured_messages.append(msg)

    elapsed_s = round(time.perf_counter() - t0, 2)
    df = result.to_pandas()
    summary = summarize_ragas_dataframe(df)
    det_diag = compute_deterministic_retrieval_diagnostics(records)

    return {
        "ragas_version": "0.4.4",
        "judge_model": judge_model,
        "embed_model": embed_model,
        "max_workers": max_workers,
        "timeout_s": timeout_s,
        "eval_elapsed_s": elapsed_s,
        "questions_evaluated": len(records),
        "warnings_recorded": captured_messages,
        "deterministic_retrieval": det_diag,
        **summary,
    }
