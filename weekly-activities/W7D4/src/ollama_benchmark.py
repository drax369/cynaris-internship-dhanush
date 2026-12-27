"""W7D4 Ollama local inference suite: 5 prompt profiles + sequential llama3.2:3b vs qwen2.5:3b comparison."""

from __future__ import annotations

from dataclasses import dataclass
import json
from statistics import mean
from typing import Any

from W7_shared.ollama_client import (
    DEFAULT_ALT_CHAT_MODEL,
    DEFAULT_CHAT_MODEL,
    DEFAULT_EMBED_MODEL,
    GenerationParams,
    OllamaAPIClient,
)


FIVE_DISTINCT_PROMPTS: tuple[dict[str, Any], ...] = (
    {
        "prompt_id": "P1_CONCEPT_EXPLANATION",
        "category": "rag_concept",
        "system": "You are a senior ML instructor. Explain clearly in 3 concise bullet points.",
        "prompt": "Explain why cosine similarity with normalized embeddings is commonly chosen for semantic vector search.",
        "temperature": 0.1,
        "num_predict": 180,
    },
    {
        "prompt_id": "P2_SUMMARIZATION",
        "category": "summarization",
        "system": "Summarize the provided passage accurately in exactly 2 sentences without adding outside claims.",
        "prompt": (
            "Text: Running two 3B quantized LLMs simultaneously on a 6 GB RTX 4050 exceeds comfortable VRAM capacity "
            "once KV caches and CUDA runtime buffers are allocated. Sequential execution with keep_alive=0 avoids "
            "CPU offload slowdowns while keeping response latency predictable."
        ),
        "temperature": 0.0,
        "num_predict": 140,
    },
    {
        "prompt_id": "P3_STRUCTURED_JSON",
        "category": "json_extraction",
        "system": "Return valid JSON only with no markdown fences and exact keys: algorithm, k1, b.",
        "prompt": "Extract the Okapi BM25 parameters from: 'We configure Okapi BM25 with saturation k1 = 1.5 and length normalization b = 0.75.'",
        "temperature": 0.0,
        "num_predict": 120,
    },
    {
        "prompt_id": "P4_PYTHON_CODE",
        "category": "coding",
        "system": "Provide a clean Python function with type hints and a one-line docstring. No extra chatter.",
        "prompt": "Write a Python function `dedupe_preserve_order(items: list[str]) -> list[str]` that deduplicates strings cleanly.",
        "temperature": 0.1,
        "num_predict": 200,
    },
    {
        "prompt_id": "P5_ABSTENTION_SAFETY",
        "category": "grounded_abstention",
        "system": "Answer ONLY from the stated context. If the answer is missing, reply exactly: 'Insufficient evidence in context.'",
        "prompt": "Context: ChromaDB uses HNSW cosine indexing in Week 7.\nQuestion: What was the Q3 server electricity bill in Tokyo?",
        "temperature": 0.0,
        "num_predict": 60,
    },
)


THREE_COMPARISON_QUESTIONS: tuple[dict[str, Any], ...] = (
    {
        "qid": "CMP1_COLD_RAG_TRADEOFF",
        "label": "Cold Start + Technical Explanation",
        "system": "You are an AI systems engineer. Answer in 4 concise bullet points using exact technical terms.",
        "prompt": (
            "Compare BM25 lexical retrieval and dense bi-encoder embeddings across exact error-code lookup, "
            "paraphrased queries, and per-query latency."
        ),
        "expected_terms": ["bm25", "dense", "latency", "paraphrase"],
        "requires_json": False,
        "temperature": 0.1,
        "num_predict": 220,
    },
    {
        "qid": "CMP2_WARM_PYTHON_LOGIC",
        "label": "Warm Inference + Structured Reasoning",
        "system": "Return ONLY a short Python function `precision_at_k(hits: list[bool], k: int) -> float` with edge-case guard and 1-sentence complexity note.",
        "prompt": "Implement `precision_at_k(hits: list[bool], k: int) -> float` safely raising ValueError when k <= 0.",
        "expected_terms": ["def precision_at_k", "ValueError", "float"],
        "requires_json": False,
        "temperature": 0.1,
        "num_predict": 220,
    },
    {
        "qid": "CMP3_WARM_JSON_INSTRUCTION",
        "label": "Warm Inference + Strict JSON Schema",
        "system": "Respond with ONLY a valid JSON object containing keys: framework, vector_store, metric, k. Do not wrap in markdown.",
        "prompt": (
            "Convert this specification to JSON: 'Use LlamaIndex paired with ChromaVectorStore and cosine distance at top k = 3.'"
        ),
        "expected_terms": ["LlamaIndex", "ChromaVectorStore", "cosine"],
        "requires_json": True,
        "temperature": 0.0,
        "num_predict": 140,
    },
)


def check_json_validity(text: str) -> bool:
    """Check whether output parses cleanly as strict JSON (no extra wrapper text)."""
    try:
        parsed = json.loads(text.strip())
        return isinstance(parsed, dict)
    except Exception:
        return False


def score_response_rubric(text: str, item: dict[str, Any]) -> dict[str, Any]:
    """Compute transparent automated quality checks (term coverage, JSON compliance, concise rubric 1-5)."""
    lowered = text.lower()
    expected = item.get("expected_terms", [])
    matched = [term for term in expected if term.lower() in lowered]
    term_coverage = len(matched) / max(1, len(expected))
    json_ok = check_json_validity(text) if item.get("requires_json") else None

    adherence = 5 if (json_ok is True or (json_ok is None and len(text.split()) >= 12)) else 2
    accuracy_score = max(1, min(5, round(1 + 4 * term_coverage)))
    completeness_score = 5 if (term_coverage >= 0.75 and len(text.split()) >= 15) else (4 if term_coverage >= 0.5 else 2)
    if item.get("requires_json") and json_ok:
        completeness_score = 5 if term_coverage >= 0.66 else 4

    overall = round((adherence + accuracy_score + completeness_score) / 3.0, 2)
    return {
        "matched_terms": matched,
        "term_coverage": round(term_coverage, 2),
        "strict_json_valid": json_ok,
        "instruction_adherence_5": adherence,
        "accuracy_5": accuracy_score,
        "completeness_5": completeness_score,
        "overall_rubric_5": overall,
    }


@dataclass
class OllamaComparisonSuite:
    """Runs W7D4 model verification, 5-prompt suite, and sequential 2-model comparison."""

    client: OllamaAPIClient
    primary_model: str = DEFAULT_CHAT_MODEL
    secondary_model: str = DEFAULT_ALT_CHAT_MODEL
    embed_model: str = DEFAULT_EMBED_MODEL

    def verify_environment(self) -> dict[str, bool]:
        required = [self.primary_model, self.secondary_model, self.embed_model]
        status = self.client.verify_models(required)
        missing = [m for m, ok in status.items() if not ok]
        if missing:
            raise RuntimeError(f"Missing required Ollama models: {missing}")
        return status

    def run_five_prompts(self) -> list[dict[str, Any]]:
        """Execute 5 diverse prompt categories on the primary local model."""
        results: list[dict[str, Any]] = []
        for idx, spec in enumerate(FIVE_DISTINCT_PROMPTS):
            params = GenerationParams(
                model=self.primary_model,
                system_prompt=spec["system"],
                temperature=spec["temperature"],
                num_predict=spec["num_predict"],
                seed=42,
            )
            res = self.client.generate(spec["prompt"], params=params)
            json_valid = check_json_validity(res.response) if spec["category"] == "json_extraction" else None
            results.append(
                {
                    "prompt_id": spec["prompt_id"],
                    "category": spec["category"],
                    "phase": "cold_or_warm_first" if idx == 0 else "warm",
                    "latency_ms": res.latency_ms,
                    "load_duration_ms": res.load_duration_ms,
                    "eval_count": res.eval_count,
                    "word_count": res.word_count,
                    "char_count": res.char_count,
                    "json_valid": json_valid,
                    "response": res.response,
                }
            )
        return results

    def compare_models_sequentially(
        self,
        models: tuple[str, str] | None = None,
        questions: tuple[dict[str, Any], ...] = THREE_COMPARISON_QUESTIONS,
    ) -> dict[str, Any]:
        """Run identical 3 questions sequentially per model after unloading prior model (`keep_alive=0`)."""
        model_pair = models or (self.primary_model, self.secondary_model)
        per_model: dict[str, list[dict[str, Any]]] = {}
        model_summaries: dict[str, dict[str, Any]] = {}

        for model_name in model_pair:
            # Evict both models first so every model benchmark starts with a verifiable cold load.
            for m in model_pair:
                self.client.unload_model(m)

            rows: list[dict[str, Any]] = []
            for idx, q in enumerate(questions):
                params = GenerationParams(
                    model=model_name,
                    system_prompt=q["system"],
                    temperature=q["temperature"],
                    num_predict=q["num_predict"],
                    seed=42,
                )
                res = self.client.generate(q["prompt"], params=params)
                rubric = score_response_rubric(res.response, q)
                rows.append(
                    {
                        "qid": q["qid"],
                        "label": q["label"],
                        "state": "cold" if idx == 0 else "warm",
                        "latency_ms": res.latency_ms,
                        "load_duration_ms": res.load_duration_ms,
                        "prompt_eval_count": res.prompt_eval_count,
                        "eval_count": res.eval_count,
                        "word_count": res.word_count,
                        "char_count": res.char_count,
                        "rubric": rubric,
                        "response": res.response,
                    }
                )
            # Evict after finishing this model so VRAM stays clean for the next model.
            self.client.unload_model(model_name)

            warm_latencies = [r["latency_ms"] for r in rows[1:]] or [rows[0]["latency_ms"]]
            per_model[model_name] = rows
            model_summaries[model_name] = {
                "cold_latency_ms": rows[0]["latency_ms"],
                "cold_load_duration_ms": rows[0]["load_duration_ms"],
                "warm_mean_latency_ms": round(mean(warm_latencies), 2),
                "mean_word_count": round(mean(r["word_count"] for r in rows), 1),
                "mean_rubric_5": round(mean(r["rubric"]["overall_rubric_5"] for r in rows), 2),
                "json_valid_cmp3": rows[-1]["rubric"]["strict_json_valid"],
            }

        return {"models": list(model_pair), "per_model": per_model, "summaries": model_summaries}
