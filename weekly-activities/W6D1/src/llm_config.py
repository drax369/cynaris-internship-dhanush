"""Shared environment-driven Ollama & logging configuration for Week 6 LangChain modules."""

from __future__ import annotations

import logging
import os
import socket
from typing import Optional
from urllib.parse import urlparse

from langchain_ollama import ChatOllama, OllamaEmbeddings

DEFAULT_OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
DEFAULT_CHAT_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
DEFAULT_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")


def get_logger(name: str) -> logging.Logger:
    """Return a consistently formatted Week 6 module logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s", "%H:%M:%S")
        )
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


def is_ollama_online(base_url: Optional[str] = None, timeout_sec: float = 1.5) -> bool:
    """Check whether local Ollama HTTP socket accepts connections."""
    target = (base_url or DEFAULT_OLLAMA_BASE_URL).strip()
    parsed = urlparse(target)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 11434
    try:
        with socket.create_connection((host, port), timeout=timeout_sec):
            return True
    except OSError:
        return False


def build_chat_ollama(
    model: Optional[str] = None,
    temperature: float = 0.2,
    num_predict: int = 256,
    base_url: Optional[str] = None,
) -> ChatOllama:
    """Create a validated LangChain ChatOllama instance with environment defaults."""
    chosen_model = (model or DEFAULT_CHAT_MODEL).strip()
    if not chosen_model:
        raise ValueError("Ollama chat model name must be non-empty.")
    if not (0.0 <= float(temperature) <= 2.0):
        raise ValueError(f"Temperature must be between 0.0 and 2.0, got {temperature}.")
    if int(num_predict) <= 0:
        raise ValueError(f"num_predict must be positive, got {num_predict}.")

    return ChatOllama(
        model=chosen_model,
        base_url=(base_url or DEFAULT_OLLAMA_BASE_URL).strip(),
        temperature=float(temperature),
        num_predict=int(num_predict),
    )


def build_ollama_embeddings(
    model: Optional[str] = None,
    base_url: Optional[str] = None,
) -> OllamaEmbeddings:
    """Create a consistent LangChain OllamaEmbeddings instance for indexing and querying."""
    chosen_embed = (model or DEFAULT_EMBED_MODEL).strip()
    if not chosen_embed:
        raise ValueError("Ollama embedding model name must be non-empty.")
    return OllamaEmbeddings(
        model=chosen_embed,
        base_url=(base_url or DEFAULT_OLLAMA_BASE_URL).strip(),
    )
