"""ChromaDB persistent client and Windows-safe collection lifecycle helpers."""

from __future__ import annotations

import gc
import hashlib
from pathlib import Path
from typing import Any

import chromadb


def sha256_text(text: str) -> str:
    """Compute stable SHA-256 content hash for deduplication."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def open_persistent_client(persist_dir: Path | str) -> chromadb.ClientAPI:
    """Create or open a persistent ChromaDB client rooted at ``persist_dir``."""
    target = Path(persist_dir)
    target.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(target))


def get_or_create_cosine_collection(
    client: chromadb.ClientAPI,
    collection_name: str,
    metadata_extra: dict[str, Any] | None = None,
) -> chromadb.Collection:
    """Open or create a cosine-distance ChromaDB collection cleanly."""
    meta: dict[str, Any] = {"hnsw:space": "cosine"}
    if metadata_extra:
        meta.update(metadata_extra)
    return client.get_or_create_collection(name=collection_name, metadata=meta)


def close_chroma_client(client: chromadb.ClientAPI | None) -> None:
    """Best-effort disposal of ChromaDB client handles and shared system cache."""
    if client is None:
        return
    try:
        system = getattr(client, "_system", None)
        if system is not None and hasattr(system, "stop"):
            system.stop()
    except Exception:
        pass
    try:
        from chromadb.api.client import SharedSystemClient

        SharedSystemClient.clear_system_cache()
    except Exception:
        pass
    del client
    gc.collect()
