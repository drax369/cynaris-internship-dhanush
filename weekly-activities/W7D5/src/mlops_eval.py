"""MLOps experiment tracking (MLflow) and RAG evaluation (Ragas + deterministic grounding diagnostics)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mlflow


def log_capstone_run_to_mlflow(
    run_name: str,
    params: dict[str, Any],
    metrics: dict[str, float],
    tracking_dir: Path,
    experiment_name: str = "W7D5_MultiDoc_RAG_Capstone",
    artifact_paths: list[Path] | None = None,
) -> str:
    """Log RAG parameters, latency metrics, and evaluation scores into a local SQLite MLflow backend."""
    tracking_dir.mkdir(parents=True, exist_ok=True)
    db_path = (tracking_dir / "mlflow.db").resolve()
    artifact_dir = (tracking_dir / "artifacts").resolve()
    artifact_dir.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(f"sqlite:///{db_path.as_posix()}")
    client = mlflow.tracking.MlflowClient()
    existing_exp = client.get_experiment_by_name(experiment_name)
    if existing_exp is None:
        exp_id = mlflow.create_experiment(experiment_name, artifact_location=artifact_dir.as_uri())
    else:
        exp_id = existing_exp.experiment_id

    with mlflow.start_run(experiment_id=exp_id, run_name=run_name) as run:
        for key, value in params.items():
            mlflow.log_param(str(key), str(value)[:250])
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                mlflow.log_metric(str(key), float(value))
        for path in artifact_paths or []:
            if path.exists() and path.is_file():
                mlflow.log_artifact(str(path))
        return run.info.run_id


def compute_groundedness_diagnostics(records: list[dict[str, Any]]) -> dict[str, float]:
    """Compute transparent deterministic RAG diagnostics (citation rate, refusal accuracy, latency)."""
    if not records:
        return {
            "total_queries": 0.0,
            "citation_rate": 0.0,
            "abstention_rate": 0.0,
            "mean_retrieval_ms": 0.0,
            "mean_generation_ms": 0.0,
        }
    answered = [r for r in records if not r.get("abstained", False)]
    abstained = [r for r in records if r.get("abstained", False)]
    cited_count = sum(1 for r in answered if r.get("citations"))
    return {
        "total_queries": float(len(records)),
        "answered_count": float(len(answered)),
        "abstained_count": float(len(abstained)),
        "citation_rate": round(cited_count / max(1, len(answered)), 4),
        "abstention_rate": round(len(abstained) / len(records), 4),
        "mean_retrieval_ms": round(sum(float(r.get("retrieval_ms", 0.0)) for r in records) / len(records), 2),
        "mean_generation_ms": round(sum(float(r.get("generation_ms", 0.0)) for r in records) / len(records), 2),
    }


def evaluate_with_ragas_ollama(
    records: list[dict[str, Any]],
    chat_model: str = "llama3.2:3b",
    embed_model: str = "nomic-embed-text",
    ollama_url: str = "http://127.0.0.1:11434",
) -> dict[str, Any]:
    """Evaluate answered Q&A traces with Ragas using local ChatOllama + OllamaEmbeddings wrappers.

    Returns exact scores or an honest diagnostic message if a compact 3B model produces invalid
    structured evaluator JSON (never fabricates fallback Ragas scores).
    """
    answered = [r for r in records if not r.get("abstained", False) and r.get("contexts")]
    if not answered:
        return {"status": "skipped", "reason": "No non-abstained answered queries with context."}

    try:
        from datasets import Dataset
        from langchain_ollama import ChatOllama, OllamaEmbeddings
        from ragas import evaluate
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import AnswerRelevancy, Faithfulness

        dataset = Dataset.from_dict(
            {
                "question": [r["question"] for r in answered],
                "answer": [r["answer"] for r in answered],
                "contexts": [r["contexts"] for r in answered],
            }
        )
        judge_llm = LangchainLLMWrapper(
            ChatOllama(model=chat_model, base_url=ollama_url, temperature=0.0, num_ctx=4096)
        )
        judge_emb = LangchainEmbeddingsWrapper(
            OllamaEmbeddings(model=embed_model, base_url=ollama_url)
        )
        result = evaluate(
            dataset=dataset,
            metrics=[Faithfulness(), AnswerRelevancy()],
            llm=judge_llm,
            embeddings=judge_emb,
            raise_exceptions=False,
        )
        df = result.to_pandas()
        scores: dict[str, Any] = {}
        for col in ("faithfulness", "answer_relevancy"):
            if col in df.columns:
                valid_vals = [float(v) for v in df[col].dropna().tolist()]
                scores[col] = round(sum(valid_vals) / len(valid_vals), 4) if valid_vals else None
        return {"status": "completed", "rows_evaluated": len(df), "scores": scores}
    except Exception as exc:
        return {"status": "error", "reason": str(exc), "scores": {}}
