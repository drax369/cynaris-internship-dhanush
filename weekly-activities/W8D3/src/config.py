"""Central configuration and Haystack sandbox-safe runtime setup for W8D3."""

from __future__ import annotations

import logging
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

W8D3_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PDF_DIR = W8D3_ROOT / "data" / "pdfs"
DEFAULT_PROCESSED_DIR = W8D3_ROOT / "data" / "processed"
DEFAULT_REPORTS_DIR = W8D3_ROOT / "reports"
DEFAULT_EVIDENCE_DIR = W8D3_ROOT / "evidence"


def configure_haystack_env() -> Path:
    """Disable Haystack telemetry and ensure writable ~/.haystack path before importing haystack."""
    os.environ.setdefault("HAYSTACK_TELEMETRY_ENABLED", "False")
    home_dir = Path(os.environ.get("USERPROFILE") or os.environ.get("HOME") or str(Path.home()))
    haystack_dir = home_dir / ".haystack"
    try:
        haystack_dir.mkdir(parents=True, exist_ok=True)
        probe = haystack_dir / ".w8d3_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return haystack_dir
    except OSError:
        fallback_home = Path(tempfile.gettempdir()) / "cynaris_w8d3_haystack"
        fallback_hs = fallback_home / ".haystack"
        fallback_hs.mkdir(parents=True, exist_ok=True)
        os.environ["HOME"] = str(fallback_home)
        os.environ["USERPROFILE"] = str(fallback_home)
        return fallback_hs


def get_logger(name: str = "w8d3") -> logging.Logger:
    """Return a formatted module logger without duplicating handlers."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


@dataclass(frozen=True)
class W8D3Settings:
    """Immutable pipeline and API configuration."""

    ollama_url: str = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    chat_model: str = os.environ.get("W8D3_CHAT_MODEL", "llama3.2:3b")
    embed_model: str = os.environ.get("W8D3_EMBED_MODEL", "nomic-embed-text")
    split_length: int = 65
    split_overlap: int = 12
    top_k: int = 3
    api_host: str = os.environ.get("API_HOST", "0.0.0.0")
    api_port: int = int(os.environ.get("PORT", os.environ.get("API_PORT", "8000")))

    def __post_init__(self) -> None:
        if self.split_length <= self.split_overlap:
            raise ValueError("split_length must strictly exceed split_overlap.")
        if self.top_k < 1:
            raise ValueError("top_k must be at least 1.")
