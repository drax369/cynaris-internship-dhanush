"""Factory utilities for configuring a LangChain-compatible Groq chat model."""

from __future__ import annotations

import math
import os

from langchain_groq import ChatGroq
from pydantic import SecretStr

DEFAULT_TEMPERATURE = 0.0
_PLACEHOLDER_API_KEY = "your_groq_api_key_here"
_PLACEHOLDER_MODEL = "your_groq_model_here"


def _resolve_required_env(
    explicit_value: str | None,
    env_var: str,
    placeholder: str,
) -> str:
    """Resolve and validate a required configuration string without exposing secrets."""
    raw = explicit_value if explicit_value is not None else os.environ.get(env_var)
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{env_var} is missing or blank. Set a valid {env_var} value.")

    cleaned = raw.strip()
    if cleaned == placeholder:
        raise ValueError(
            f"{env_var} is still set to the example placeholder value. "
            f"Configure a valid {env_var}."
        )
    return cleaned


def _validate_temperature(temperature: float) -> float:
    """Validate that sampling temperature is a finite number in [0.0, 2.0]."""
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise ValueError(
            f"temperature must be a numeric value in [0.0, 2.0], got {temperature!r}."
        )
    value = float(temperature)
    if not math.isfinite(value) or value < 0.0 or value > 2.0:
        raise ValueError(
            f"temperature must be between 0.0 and 2.0 inclusive, got {temperature!r}."
        )
    return value


def create_groq_chat_model(
    model_name: str | None = None,
    api_key: str | None = None,
    temperature: float = DEFAULT_TEMPERATURE,
) -> ChatGroq:
    """Create a LangChain-compatible ``ChatGroq`` instance from environment config.

    Reads ``GROQ_API_KEY`` and ``GROQ_MODEL`` from environment variables when
    explicit arguments are omitted. Constructing the model initializes the client
    configuration locally and does not invoke the Groq API.

    Args:
        model_name: Optional Groq model identifier override. Defaults to ``GROQ_MODEL``.
        api_key: Optional Groq API key override. Defaults to ``GROQ_API_KEY``.
        temperature: Sampling temperature in ``[0.0, 2.0]``. Defaults to ``0.0``.

    Returns:
        Configured :class:`langchain_groq.ChatGroq` instance compatible with
        :class:`src.generation.answer_generator.AnswerGenerator`.

    Raises:
        ValueError: If ``GROQ_API_KEY``, ``GROQ_MODEL``, or ``temperature`` is invalid.
    """
    resolved_api_key = _resolve_required_env(
        api_key,
        env_var="GROQ_API_KEY",
        placeholder=_PLACEHOLDER_API_KEY,
    )
    resolved_model = _resolve_required_env(
        model_name,
        env_var="GROQ_MODEL",
        placeholder=_PLACEHOLDER_MODEL,
    )
    validated_temperature = _validate_temperature(temperature)

    return ChatGroq(
        model=resolved_model,
        api_key=SecretStr(resolved_api_key),
        temperature=validated_temperature,
    )
