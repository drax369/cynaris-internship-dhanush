"""Offline automated tests for W7D4 Ollama API wrapper, 5-prompt suite, and sequential comparison."""

from __future__ import annotations

from unittest.mock import MagicMock

from W7_shared.ollama_client import GenerationResult
from W7D4.src.ollama_benchmark import FIVE_DISTINCT_PROMPTS, OllamaComparisonSuite, check_json_validity


def test_w7d4_five_prompts_and_sequential_comparison_offline() -> None:
    mock_client = MagicMock()
    mock_client.verify_models.return_value = {
        "llama3.2:3b": True,
        "qwen2.5:3b": True,
        "nomic-embed-text": True,
    }

    def fake_generate(prompt: str, params=None, system_prompt=None) -> GenerationResult:
        model = params.model if params else "llama3.2:3b"
        if "json" in (params.system_prompt.lower() if params else ""):
            if "BM25" in prompt:
                body = '{"algorithm": "Okapi BM25", "k1": 1.5, "b": 0.75}'
            else:
                body = '{"framework": "LlamaIndex", "vector_store": "ChromaVectorStore", "metric": "cosine", "k": 3}'
        elif "precision_at_k" in prompt:
            body = (
                "def precision_at_k(hits: list[bool], k: int) -> float:\n"
                "    if k <= 0:\n        raise ValueError('k must be positive')\n"
                "    return sum(hits[:k]) / float(k)\n"
                "Time complexity is O(k) to slice and sum booleans cleanly."
            )
        elif "Tokyo" in prompt:
            body = "Insufficient evidence in context."
        else:
            body = "BM25 excels on lexical tokens while dense semantic search handles paraphrases with lower latency tradeoffs."
        return GenerationResult(
            model=model,
            prompt=prompt,
            response=body,
            latency_ms=420.0 if "BM25 lexical" in prompt else 110.0,
            prompt_eval_count=30,
            eval_count=25,
            load_duration_ms=250.0 if "BM25 lexical" in prompt else 0.0,
        )

    mock_client.generate.side_effect = fake_generate

    suite = OllamaComparisonSuite(client=mock_client)
    status = suite.verify_environment()
    assert all(status.values())

    five = suite.run_five_prompts()
    assert len(five) == len(FIVE_DISTINCT_PROMPTS) == 5
    assert check_json_validity(five[2]["response"]) is True

    comp = suite.compare_models_sequentially()
    assert comp["models"] == ["llama3.2:3b", "qwen2.5:3b"]
    assert len(comp["per_model"]["llama3.2:3b"]) == 3
    assert len(comp["per_model"]["qwen2.5:3b"]) == 3
    assert comp["summaries"]["llama3.2:3b"]["json_valid_cmp3"] is True
    assert mock_client.unload_model.call_count >= 4
