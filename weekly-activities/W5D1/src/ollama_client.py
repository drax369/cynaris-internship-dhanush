"""Reusable Ollama REST API client supporting system prompts, metadata, and resilient errors."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import time
from typing import Any, Dict, List, Optional

import requests


class OllamaError(RuntimeError):
    """Base exception for Ollama client failures."""


class OllamaConnectionError(OllamaError):
    """Raised when the local Ollama daemon cannot be reached."""


class OllamaTimeoutError(OllamaError):
    """Raised when an Ollama API call exceeds the configured timeout."""


class OllamaModelNotFoundError(OllamaError):
    """Raised when the requested Ollama model tag is unavailable."""


class OllamaAPIError(OllamaError):
    """Raised for unexpected HTTP errors or malformed API payloads."""


@dataclass(frozen=True)
class OllamaResponse:
    """Structured Ollama chat/generation output with token and latency telemetry."""

    model: str
    content: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    tokens_per_second: float
    done_reason: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class OllamaClient:
    """Lightweight, reusable client for local Ollama inference, health checks, and embeddings."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        default_timeout: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.default_timeout = float(default_timeout)

    def _request(
        self,
        method: str,
        endpoint: str,
        payload: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        url = f"{self.base_url}{endpoint}"
        req_timeout = self.default_timeout if timeout is None else float(timeout)
        try:
            resp = requests.request(method=method, url=url, json=payload, timeout=req_timeout)
        except requests.Timeout as exc:
            raise OllamaTimeoutError(f"Ollama request timed out after {req_timeout:.1f}s: {url}") from exc
        except requests.ConnectionError as exc:
            raise OllamaConnectionError(
                f"Cannot reach local Ollama service at {self.base_url}. Ensure `ollama serve` is running."
            ) from exc
        except requests.RequestException as exc:
            raise OllamaAPIError(f"Unexpected network error calling Ollama: {exc}") from exc

        if resp.status_code == 404:
            detail = resp.text.strip()
            raise OllamaModelNotFoundError(f"Ollama resource or model not found ({url}): {detail}")
        if not resp.ok:
            raise OllamaAPIError(f"Ollama HTTP {resp.status_code}: {resp.text.strip()}")

        try:
            return resp.json()
        except ValueError as exc:
            raise OllamaAPIError(f"Invalid JSON returned from Ollama endpoint {url}") from exc

    def is_available(self, timeout: float = 2.0) -> bool:
        """Check whether the local Ollama daemon responds to /api/tags."""
        try:
            self._request("GET", "/api/tags", timeout=timeout)
            return True
        except OllamaError:
            return False

    def list_models(self, timeout: float = 5.0) -> List[Dict[str, Any]]:
        """Return installed Ollama model manifests from /api/tags."""
        data = self._request("GET", "/api/tags", timeout=timeout)
        return list(data.get("models", []))

    def show_model(self, model: str, timeout: float = 10.0) -> Dict[str, Any]:
        """Inspect model family, parameter count, quantization, and context metadata."""
        if not model or not model.strip():
            raise ValueError("Model name must be non-empty.")
        return self._request("POST", "/api/show", payload={"model": model.strip()}, timeout=timeout)

    def generate(
        self,
        prompt: str,
        model: str = "llama3.2:3b",
        system_prompt: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 256,
        timeout: Optional[float] = None,
    ) -> OllamaResponse:
        """Run chat completion against local Ollama with explicit system/user separation."""
        if not model or not model.strip():
            raise ValueError("Model tag must be a non-empty string.")
        if not prompt or not prompt.strip():
            raise ValueError("User prompt must not be empty.")
        if not (0.0 <= float(temperature) <= 2.0):
            raise ValueError(f"Temperature must be in [0.0, 2.0], got {temperature}.")
        if int(max_tokens) <= 0:
            raise ValueError(f"max_tokens must be positive, got {max_tokens}.")

        messages: List[Dict[str, str]] = []
        if system_prompt and system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt.strip()})
        messages.append({"role": "user", "content": prompt.strip()})

        payload: Dict[str, Any] = {
            "model": model.strip(),
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": float(temperature),
                "num_predict": int(max_tokens),
            },
        }

        t0 = time.perf_counter()
        raw = self._request("POST", "/api/chat", payload=payload, timeout=timeout)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        message = raw.get("message") or {}
        content = str(message.get("content", "")).strip()
        prompt_tokens = int(raw.get("prompt_eval_count") or 0)
        completion_tokens = int(raw.get("eval_count") or 0)
        eval_ns = int(raw.get("eval_duration") or 0)
        tps = (completion_tokens / (eval_ns / 1e9)) if eval_ns > 0 else (
            completion_tokens / (elapsed_ms / 1000.0) if elapsed_ms > 0 else 0.0
        )

        return OllamaResponse(
            model=str(raw.get("model", model.strip())),
            content=content,
            latency_ms=round(elapsed_ms, 2),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            tokens_per_second=round(tps, 2),
            done_reason=str(raw.get("done_reason", "stop")),
        )

    def embed(
        self,
        texts: List[str],
        model: str = "nomic-embed-text",
        timeout: Optional[float] = None,
    ) -> List[List[float]]:
        """Generate dense L2-ready embeddings through Ollama /api/embed."""
        if not texts:
            return []
        payload = {"model": model.strip(), "input": [str(t) for t in texts]}
        raw = self._request("POST", "/api/embed", payload=payload, timeout=timeout)
        embeddings = raw.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(texts):
            raise OllamaAPIError("Malformed /api/embed payload from Ollama.")
        return [[float(x) for x in vec] for vec in embeddings]
