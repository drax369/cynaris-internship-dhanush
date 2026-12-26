"""W5D1 Offline & Live Tests for OllamaClient, error handling, and response telemetry."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
import requests

from W5D1.src.ollama_client import (
    OllamaAPIError,
    OllamaClient,
    OllamaConnectionError,
    OllamaModelNotFoundError,
    OllamaTimeoutError,
)


def test_ollama_generate_success_and_system_prompt() -> None:
    """Verify chat payload structure, system prompt injection, and token/TPS metrics."""
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.ok = True
    mock_resp.json.return_value = {
        "model": "llama3.2:3b",
        "message": {"role": "assistant", "content": "Cosine similarity measures the angle between vectors."},
        "prompt_eval_count": 32,
        "eval_count": 12,
        "eval_duration": 200_000_000,
        "done_reason": "stop",
    }

    client = OllamaClient(base_url="http://127.0.0.1:11434")
    with patch("W5D1.src.ollama_client.requests.request", return_value=mock_resp) as req_mock:
        result = client.generate(
            prompt="Define cosine similarity briefly.",
            model="llama3.2:3b",
            system_prompt="You are concise.",
            temperature=0.1,
            max_tokens=100,
        )

    assert result.model == "llama3.2:3b"
    assert "Cosine similarity" in result.content
    assert result.prompt_tokens == 32
    assert result.completion_tokens == 12
    assert result.total_tokens == 44
    assert result.tokens_per_second == 60.0

    sent_payload = req_mock.call_args.kwargs["json"]
    assert sent_payload["messages"][0] == {"role": "system", "content": "You are concise."}
    assert sent_payload["messages"][1] == {"role": "user", "content": "Define cosine similarity briefly."}
    assert sent_payload["options"] == {"temperature": 0.1, "num_predict": 100}


def test_ollama_invalid_model_raises_not_found() -> None:
    """Verify HTTP 404 from Ollama maps to OllamaModelNotFoundError."""
    mock_resp = MagicMock()
    mock_resp.status_code = 404
    mock_resp.ok = False
    mock_resp.text = '{"error":"model \'missing:9b\' not found"}'

    client = OllamaClient()
    with patch("W5D1.src.ollama_client.requests.request", return_value=mock_resp):
        with pytest.raises(OllamaModelNotFoundError):
            client.generate(prompt="Hello", model="missing:9b")


def test_ollama_timeout_raises_timeout_error() -> None:
    """Verify requests.Timeout maps to OllamaTimeoutError."""
    client = OllamaClient(default_timeout=1.5)
    with patch("W5D1.src.ollama_client.requests.request", side_effect=requests.Timeout("timed out")):
        with pytest.raises(OllamaTimeoutError):
            client.generate(prompt="Hello", model="llama3.2:3b", timeout=0.5)


def test_ollama_service_unavailable_returns_false_and_raises() -> None:
    """Verify unreachable Ollama service triggers safe is_available=False and OllamaConnectionError."""
    client = OllamaClient(base_url="http://127.0.0.1:59999")
    with patch("W5D1.src.ollama_client.requests.request", side_effect=requests.ConnectionError("refused")):
        assert client.is_available() is False
        with pytest.raises(OllamaConnectionError):
            client.list_models()


def test_ollama_validation_errors_and_malformed_http() -> None:
    """Verify parameter validation and HTTP 500 error propagation."""
    client = OllamaClient()
    with pytest.raises(ValueError):
        client.generate(prompt="", model="llama3.2:3b")
    with pytest.raises(ValueError):
        client.generate(prompt="Hi", model="llama3.2:3b", temperature=3.5)
    with pytest.raises(ValueError):
        client.generate(prompt="Hi", model="llama3.2:3b", max_tokens=0)

    mock_err = MagicMock()
    mock_err.status_code = 500
    mock_err.ok = False
    mock_err.text = "internal error"
    with patch("W5D1.src.ollama_client.requests.request", return_value=mock_err):
        with pytest.raises(OllamaAPIError):
            client.generate(prompt="Hi", model="llama3.2:3b")
