"""Configuration, dataclasses, and structured logging for W8D5 Capstone."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

W8D5_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SAMPLE_DOCS_DIR = W8D5_ROOT / "data" / "sample_docs"
DEFAULT_PROCESSED_DIR = W8D5_ROOT / "data" / "processed"
DEFAULT_CHROMA_DIR = W8D5_ROOT / "data" / "chroma_store"
DEFAULT_REPORTS_DIR = W8D5_ROOT / "reports"
DEFAULT_EVIDENCE_DIR = W8D5_ROOT / "evidence"


def get_logger(name: str = "w8d5") -> logging.Logger:
    """Return a clean console logger without duplicate handlers."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s"))
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


@dataclass(frozen=True)
class W8D5Settings:
    """Validated runtime settings for local hybrid RAG inference."""

    ollama_base_url: str = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    chat_model: str = os.environ.get("W8D5_CHAT_MODEL", "llama3.2:3b")
    embed_model: str = os.environ.get("W8D5_EMBED_MODEL", "nomic-embed-text")
    chunk_size: int = 750
    chunk_overlap: int = 120
    top_k: int = 4
    rrf_k: int = 60
    dense_weight: float = 0.55
    bm25_weight: float = 0.45
    min_dense_similarity: float = 0.50
    min_bm25_fallback_score: float = 2.25
    max_upload_mb: int = 25
    collection_name: str = "w8d5_research_kb"
    ollama_timeout_s: float = 60.0

    def __post_init__(self) -> None:
        if self.chunk_size < 100:
            raise ValueError("chunk_size must be >= 100 characters.")
        if not (0 <= self.chunk_overlap < self.chunk_size):
            raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size.")
        if self.top_k < 1:
            raise ValueError("top_k must be >= 1.")
        if self.rrf_k < 1:
            raise ValueError("rrf_k must be >= 1.")
        if self.max_upload_mb < 1:
            raise ValueError("max_upload_mb must be >= 1.")
