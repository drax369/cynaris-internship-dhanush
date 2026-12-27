"""Shared Ollama HTTP client, health checks, timing utilities, and Haystack runtime config."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import time
from typing import Any
from urllib.parse import urlparse

import requests


DEFAULT_OLLAMA_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
DEFAULT_CHAT_MODEL = "llama3.2:3b"
DEFAULT_ALT_CHAT_MODEL = "qwen2.5:3b"
DEFAULT_EMBED_MODEL = "nomic-embed-text"


class OllamaError(RuntimeError):
    """Base error for Week 7 Ollama client failures."""


class OllamaConnectionError(OllamaError):
    """Raised when the local Ollama daemon cannot be reached."""


class OllamaTimeoutError(OllamaError):
    """Raised when an Ollama HTTP request exceeds the configured timeout."""


class OllamaModelNotFoundError(OllamaError):
    """Raised when a requested model tag is not available locally."""


def configure_haystack_runtime(fallback_home: Path | None = None) -> Path:
    """Disable telemetry and ensure Haystack's config directory resolves to a writable location.

    Haystack attempts to create ``~/.haystack`` at import time. When running inside restricted
    sandboxes where the OS user profile is read-only, this helper falls back cleanly to a
    writable directory without altering user system configuration.
    """
    os.environ.setdefault("HAYSTACK_TELEMETRY_ENABLED", "False")
    current_home = Path(os.environ.get("USERPROFILE") or os.environ.get("HOME") or str(Path.home()))
    haystack_dir = current_home / ".haystack"
    try:
        haystack_dir.mkdir(parents=True, exist_ok=True)
        probe = haystack_dir / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return haystack_dir
    except OSError:
        target = fallback_home or (Path(__file__).resolve().parent / ".runtime_home")
        target_haystack = target / ".haystack"
        target_haystack.mkdir(parents=True, exist_ok=True)
        os.environ["HOME"] = str(target)
        os.environ["USERPROFILE"] = str(target)
        return target_haystack


def normalize_model_name(name: str) -> str:
    """Normalize Ollama tag names so ``nomic-embed-text`` matches ``nomic-embed-text:latest``."""
    cleaned = name.strip()
    return cleaned if ":" in cleaned else f"{cleaned}:latest"


@dataclass(frozen=True)
class GenerationParams:
    """Configurable generation parameters passed to Ollama inference endpoints."""

    model: str = DEFAULT_CHAT_MODEL
    system_prompt: str = (
        "You are a precise technical AI assistant. Follow instructions strictly and ground "
        "every factual statement in supplied evidence."
    )
    temperature: float = 0.1
    top_p: float = 0.9
    num_predict: int = 384
    num_ctx: int = 4096
    seed: int = 42
    keep_alive: str | int = "5m"
    timeout_s: float = 120.0

    def to_ollama_options(self) -> dict[str, Any]:
        """Serialize sampling/runtime options for Ollama's REST API."""
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "num_predict": self.num_predict,
            "num_ctx": self.num_ctx,
            "seed": self.seed,
        }


@dataclass(frozen=True)
class GenerationResult:
    """Structured generation response with timing and token telemetry."""

    model: str
    prompt: str
    response: str
    latency_ms: float
    prompt_eval_count: int = 0
    eval_count: int = 0
    load_duration_ms: float = 0.0
    raw_metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def word_count(self) -> int:
        return len(self.response.split())

    @property
    def char_count(self) -> int:
        return len(self.response)


@dataclass(frozen=True)
class EmbeddingResult:
    """Structured embedding response with dimension and latency metadata."""

    model: str
    embeddings: list[list[float]]
    dimension: int
    latency_ms: float


class OllamaAPIClient:
    """Reusable HTTP client for Ollama local inference, embeddings, and model inventory."""

    def __init__(
        self,
        base_url: str = DEFAULT_OLLAMA_URL,
        timeout_s: float = 120.0,
        session: requests.Session | None = None,
    ) -> None:
        parsed = urlparse(base_url.strip())
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError(f"Invalid Ollama base URL: {base_url!r}")
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)
        self._session = session or requests.Session()

    def _request(
        self,
        method: str,
        endpoint: str,
        payload: dict[str, Any] | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{endpoint}"
        effective_timeout = float(timeout_s if timeout_s is not None else self.timeout_s)
        try:
            resp = self._session.request(
                method=method,
                url=url,
                json=payload,
                timeout=effective_timeout,
            )
        except requests.Timeout as exc:
            raise OllamaTimeoutError(
                f"Ollama request to {url} timed out after {effective_timeout:.1f}s."
            ) from exc
        except requests.RequestException as exc:
            raise OllamaConnectionError(
                f"Cannot reach Ollama server at {self.base_url}: {exc}"
            ) from exc

        if resp.status_code == 404:
            detail = resp.text.strip()
            raise OllamaModelNotFoundError(
                f"Ollama resource not found at {url}: {detail or '404 Not Found'}"
            )
        if resp.status_code >= 400:
            raise OllamaError(f"Ollama HTTP {resp.status_code} from {url}: {resp.text.strip()}")
        try:
            data = resp.json()
        except ValueError as exc:
            raise OllamaError(f"Invalid JSON response from Ollama {url}: {exc}") from exc
        return data

    def list_models(self, timeout_s: float = 10.0) -> list[dict[str, Any]]:
        """Return installed local model descriptors from ``/api/tags``."""
        data = self._request("GET", "/api/tags", timeout_s=timeout_s)
        models = data.get("models", [])
        return list(models) if isinstance(models, list) else []

    def is_available(self, timeout_s: float = 5.0) -> bool:
        """Return True if the Ollama HTTP server responds cleanly."""
        try:
            self.list_models(timeout_s=timeout_s)
            return True
        except OllamaError:
            return False

    def verify_models(self, required_models: list[str], timeout_s: float = 10.0) -> dict[str, bool]:
        """Verify each required model tag exists locally."""
        installed = {normalize_model_name(m.get("name", "")) for m in self.list_models(timeout_s=timeout_s)}
        installed_raw = {m.get("name", "") for m in self.list_models(timeout_s=timeout_s)}
        status: dict[str, bool] = {}
        for req in required_models:
            norm = normalize_model_name(req)
            status[req] = req in installed_raw or norm in installed
        return status

    def ensure_model(self, model: str) -> None:
        """Raise ``OllamaModelNotFoundError`` if ``model`` is absent from local tags."""
        status = self.verify_models([model])
        if not status.get(model, False):
            raise OllamaModelNotFoundError(
                f"Required Ollama model '{model}' is not installed locally. "
                f"Pull it first via `ollama pull {model}`."
            )

    def unload_model(self, model: str, timeout_s: float = 30.0) -> None:
        """Request Ollama to evict ``model`` from VRAM (`keep_alive=0`) for cold-start or GPU safety."""
        try:
            self._request(
                "POST",
                "/api/generate",
                payload={"model": model, "prompt": "", "keep_alive": 0, "stream": False},
                timeout_s=timeout_s,
            )
        except OllamaError:
            # Unload is best-effort for sequential VRAM management.
            pass

    def generate(
        self,
        prompt: str,
        params: GenerationParams | None = None,
        system_prompt: str | None = None,
    ) -> GenerationResult:
        """Generate a non-streaming completion from ``/api/generate``."""
        cfg = params or GenerationParams()
        effective_system = system_prompt if system_prompt is not None else cfg.system_prompt
        payload = {
            "model": cfg.model,
            "prompt": prompt,
            "system": effective_system,
            "stream": False,
            "keep_alive": cfg.keep_alive,
            "options": cfg.to_ollama_options(),
        }
        t0 = time.perf_counter()
        data = self._request("POST", "/api/generate", payload=payload, timeout_s=cfg.timeout_s)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        load_ns = float(data.get("load_duration", 0) or 0)
        return GenerationResult(
            model=cfg.model,
            prompt=prompt,
            response=str(data.get("response", "")).strip(),
            latency_ms=round(latency_ms, 2),
            prompt_eval_count=int(data.get("prompt_eval_count", 0) or 0),
            eval_count=int(data.get("eval_count", 0) or 0),
            load_duration_ms=round(load_ns / 1_000_000.0, 2),
            raw_metadata={
                "done_reason": data.get("done_reason"),
                "total_duration_ms": round(float(data.get("total_duration", 0) or 0) / 1_000_000.0, 2),
            },
        )

    def chat(
        self,
        messages: list[dict[str, str]],
        params: GenerationParams | None = None,
    ) -> GenerationResult:
        """Generate a multi-turn response from ``/api/chat``."""
        cfg = params or GenerationParams()
        payload = {
            "model": cfg.model,
            "messages": messages,
            "stream": False,
            "keep_alive": cfg.keep_alive,
            "options": cfg.to_ollama_options(),
        }
        t0 = time.perf_counter()
        data = self._request("POST", "/api/chat", payload=payload, timeout_s=cfg.timeout_s)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        msg = data.get("message", {}) if isinstance(data.get("message"), dict) else {}
        load_ns = float(data.get("load_duration", 0) or 0)
        prompt_text = messages[-1].get("content", "") if messages else ""
        return GenerationResult(
            model=cfg.model,
            prompt=prompt_text,
            response=str(msg.get("content", "")).strip(),
            latency_ms=round(latency_ms, 2),
            prompt_eval_count=int(data.get("prompt_eval_count", 0) or 0),
            eval_count=int(data.get("eval_count", 0) or 0),
            load_duration_ms=round(load_ns / 1_000_000.0, 2),
            raw_metadata={
                "done_reason": data.get("done_reason"),
                "total_duration_ms": round(float(data.get("total_duration", 0) or 0) / 1_000_000.0, 2),
            },
        )

    def embed(
        self,
        texts: list[str],
        model: str = DEFAULT_EMBED_MODEL,
        timeout_s: float = 180.0,
        keep_alive: str | int = "5m",
    ) -> EmbeddingResult:
        """Generate batch dense embeddings via Ollama ``/api/embed``."""
        if not texts:
            return EmbeddingResult(model=model, embeddings=[], dimension=0, latency_ms=0.0)
        payload = {"model": model, "input": texts, "keep_alive": keep_alive}
        t0 = time.perf_counter()
        data = self._request("POST", "/api/embed", payload=payload, timeout_s=timeout_s)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        vectors = data.get("embeddings", [])
        if not isinstance(vectors, list) or not vectors:
            raise OllamaError(f"Ollama /api/embed returned no embeddings for model '{model}'.")
        dim = len(vectors[0])
        return EmbeddingResult(
            model=model,
            embeddings=[[float(v) for v in vec] for vec in vectors],
            dimension=dim,
            latency_ms=round(latency_ms, 2),
        )
