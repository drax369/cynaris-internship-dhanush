"""Unit tests for src.generation.groq_client without making any Groq API calls."""

from __future__ import annotations

import socket
from typing import Any

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_groq import ChatGroq

import src.generation.groq_client as groq_client_module
from src.generation.answer_generator import AnswerGenerator
from src.generation.groq_client import DEFAULT_TEMPERATURE, create_groq_chat_model


@pytest.fixture(autouse=True)
def _block_network_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    """Guarantee unit tests never open network connections or contact Groq."""

    def _deny_connection(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Network call attempted during offline unit test")

    monkeypatch.setattr(socket, "create_connection", _deny_connection)


def test_create_groq_chat_model_from_env_without_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Constructs a ChatGroq instance from env vars with conservative default temperature."""
    monkeypatch.setenv("GROQ_API_KEY", "test-dummy-groq-secret-value")
    monkeypatch.setenv("GROQ_MODEL", "llama-3.1-8b-instant")

    llm = create_groq_chat_model()

    assert DEFAULT_TEMPERATURE == 0.0
    assert isinstance(llm, ChatGroq)
    assert llm.model_name == "llama-3.1-8b-instant"
    # ChatGroq normalizes temperature=0 to 1e-8 internally.
    assert llm.temperature == pytest.approx(0.0, abs=1e-6)


def test_create_groq_chat_model_with_custom_temperature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Custom temperature and mocked ChatGroq constructor receive validated arguments."""
    captured: dict[str, Any] = {}

    class _FakeChatGroq:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

        def invoke(self, prompt_value: Any) -> AIMessage:
            return AIMessage(content="mocked response")

    monkeypatch.setattr(groq_client_module, "ChatGroq", _FakeChatGroq)
    monkeypatch.setenv("GROQ_API_KEY", "test-dummy-groq-secret-value")
    monkeypatch.setenv("GROQ_MODEL", "llama-3.3-70b-versatile")

    llm = create_groq_chat_model(temperature=0.25)

    assert isinstance(llm, _FakeChatGroq)
    assert captured["model"] == "llama-3.3-70b-versatile"
    assert captured["temperature"] == 0.25
    assert captured["api_key"].get_secret_value() == "test-dummy-groq-secret-value"


def test_missing_or_blank_groq_api_key_raises_value_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing, blank, or placeholder GROQ_API_KEY raises ValueError without leaking secrets."""
    monkeypatch.setenv("GROQ_MODEL", "llama-3.1-8b-instant")

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        create_groq_chat_model()

    for bad_key in ("", "   ", "your_groq_api_key_here"):
        monkeypatch.setenv("GROQ_API_KEY", bad_key)
        with pytest.raises(ValueError, match="GROQ_API_KEY"):
            create_groq_chat_model()


def test_missing_or_blank_groq_model_raises_value_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing, blank, or placeholder GROQ_MODEL raises ValueError."""
    secret = "super-sensitive-dummy-key-do-not-leak"
    monkeypatch.setenv("GROQ_API_KEY", secret)

    monkeypatch.delenv("GROQ_MODEL", raising=False)
    with pytest.raises(ValueError, match="GROQ_MODEL") as exc_info:
        create_groq_chat_model()
    assert secret not in str(exc_info.value)

    for bad_model in ("", "   ", "your_groq_model_here"):
        monkeypatch.setenv("GROQ_MODEL", bad_model)
        with pytest.raises(ValueError, match="GROQ_MODEL") as exc_info:
            create_groq_chat_model()
        assert secret not in str(exc_info.value)


@pytest.mark.parametrize("bad_temp", [-0.1, 2.1, True, False, "0.5", float("nan"), float("inf")])
def test_invalid_temperature_raises_value_error(
    monkeypatch: pytest.MonkeyPatch,
    bad_temp: object,
) -> None:
    """Invalid sampling temperature values raise ValueError."""
    monkeypatch.setenv("GROQ_API_KEY", "test-dummy-groq-secret-value")
    monkeypatch.setenv("GROQ_MODEL", "llama-3.1-8b-instant")

    with pytest.raises(ValueError, match="temperature"):
        create_groq_chat_model(temperature=bad_temp)  # type: ignore[arg-type]


def test_answer_generator_compatibility_with_chat_groq(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Constructed ChatGroq plugs cleanly into AnswerGenerator with mocked invoke."""
    monkeypatch.setenv("GROQ_API_KEY", "test-dummy-groq-secret-value")
    monkeypatch.setenv("GROQ_MODEL", "llama-3.1-8b-instant")

    llm = create_groq_chat_model()
    monkeypatch.setattr(
        ChatGroq,
        "invoke",
        lambda self, prompt_value: AIMessage(
            content="ChromaDB persists vectors locally [source=docs/chroma.pdf, page=0]."
        ),
    )

    generator = AnswerGenerator(llm=llm)
    docs = [
        Document(
            page_content="ChromaDB persists vector embeddings locally.",
            metadata={"source": "docs/chroma.pdf", "page": 0},
        )
    ]

    result = generator.generate_answer("How does ChromaDB store vectors?", docs)

    assert "ChromaDB persists vectors locally" in result["answer"]
    assert result["sources"] == [{"source": "docs/chroma.pdf", "page": 0}]
