"""End-to-end document ingestion and vector-indexing pipeline."""

from __future__ import annotations

from pathlib import Path

from src.ingestion.document_loader import SUPPORTED_EXTENSIONS, load_documents
from src.ingestion.text_splitter import split_documents
from src.retrieval.vector_store import VectorStore


def _count_supported_files(directory: Path) -> int:
    """Count supported PDF and TXT files directly inside ``directory``."""
    return sum(
        1
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def ingest_directory(
    directory_path: str | Path,
    vector_store: VectorStore,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> dict[str, int]:
    """Load, chunk, and index all supported documents from a directory into ChromaDB.

    Workflow:
        1. Validate inputs and load PDF/TXT documents via :func:`load_documents`.
        2. Split loaded documents into overlapping chunks via :func:`split_documents`.
        3. Upsert generated chunks into ``vector_store`` using deterministic IDs.
        4. Return an ingestion summary dictionary.

    Args:
        directory_path: Path to the directory containing ``.pdf`` and/or ``.txt`` files.
        vector_store: Initialized :class:`VectorStore` instance for persistence.
        chunk_size: Maximum character size for each text chunk. Must be positive.
        chunk_overlap: Character overlap between consecutive chunks. Must be
            non-negative and smaller than ``chunk_size``.

    Returns:
        Dictionary containing:
            - ``files_processed``: Number of supported files found in ``directory_path``.
            - ``documents_loaded``: Number of non-empty LangChain documents loaded.
            - ``chunks_created``: Number of non-empty chunks produced after splitting.
            - ``chunks_added``: Net new chunks added to the collection.
            - ``collection_count``: Total chunks in the collection after ingestion.

    Raises:
        ValueError: If ``directory_path``, ``vector_store``, ``chunk_size``, or
            ``chunk_overlap`` is invalid.
        FileNotFoundError: If ``directory_path`` does not exist.
        NotADirectoryError: If ``directory_path`` is not a directory.
    """
    if not isinstance(directory_path, (str, Path)) or not str(directory_path).strip():
        raise ValueError(
            f"directory_path must be a non-empty string or Path, got {directory_path!r}."
        )
    if vector_store is None or not (
        hasattr(vector_store, "add_documents")
        and hasattr(vector_store, "get_collection_count")
    ):
        raise ValueError(
            "vector_store must provide add_documents and get_collection_count methods."
        )

    directory = Path(directory_path)
    documents = load_documents(directory)
    files_processed = _count_supported_files(directory)

    chunks = split_documents(
        documents,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    before_count = vector_store.get_collection_count()
    if chunks:
        vector_store.add_documents(chunks)
    after_count = vector_store.get_collection_count()

    return {
        "files_processed": files_processed,
        "documents_loaded": len(documents),
        "chunks_created": len(chunks),
        "chunks_added": max(0, after_count - before_count),
        "collection_count": after_count,
    }
