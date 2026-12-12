"""Document ingestion utilities for loading PDF and TXT files into LangChain Documents."""

from __future__ import annotations

import logging
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".txt"})


def _load_txt_file(path: Path) -> tuple[list[Document], int]:
    """Load a plain-text file, skipping it if its content is empty or whitespace."""
    content = path.read_text(encoding="utf-8")
    if not content.strip():
        return [], 1

    metadata = {
        "source": str(path),
        "file_type": "txt",
    }
    return [Document(page_content=content, metadata=metadata)], 0


def _load_pdf_file(path: Path) -> tuple[list[Document], int]:
    """Load a PDF file via PyPDFLoader, preserving page metadata and skipping empty pages."""
    loader = PyPDFLoader(str(path))
    raw_docs = loader.load()

    documents: list[Document] = []
    skipped = 0
    for doc in raw_docs:
        if not doc.page_content or not doc.page_content.strip():
            skipped += 1
            continue

        metadata = dict(doc.metadata) if doc.metadata else {}
        metadata["source"] = str(path)
        metadata["file_type"] = "pdf"
        documents.append(Document(page_content=doc.page_content, metadata=metadata))

    return documents, skipped


def _load_single_file(path: Path) -> tuple[list[Document], int]:
    """Validate and load a single supported file, returning (documents, skipped_count)."""
    if not path.exists():
        raise FileNotFoundError(f"Document file not found: {path}")
    if not path.is_file():
        raise IsADirectoryError(f"Expected a file path, got a non-file path: {path}")

    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(
            f"Unsupported file format '{path.suffix or '<none>'}' for '{path}'. "
            f"Supported formats: {supported}."
        )

    if suffix == ".pdf":
        return _load_pdf_file(path)
    return _load_txt_file(path)


def load_document(file_path: str | Path) -> list[Document]:
    """Load a single PDF or TXT file into a list of non-empty LangChain Documents.

    Args:
        file_path: Path to a `.pdf` or `.txt` document.

    Returns:
        A list of LangChain ``Document`` objects with preserved metadata
        (``source``, ``file_type``, and ``page`` for PDF pages when available).

    Raises:
        FileNotFoundError: If ``file_path`` does not exist.
        IsADirectoryError: If ``file_path`` points to a directory rather than a file.
        ValueError: If the file extension is not ``.pdf`` or ``.txt``.
    """
    path = Path(file_path)
    documents, skipped = _load_single_file(path)
    if skipped > 0:
        logger.warning("Skipped %d empty document(s) from '%s'.", skipped, path)
    return documents


def load_documents(
    directory_path: str | Path,
    *,
    recursive: bool = False,
) -> list[Document]:
    """Load all supported PDF and TXT files from a directory in filename order.

    Args:
        directory_path: Directory containing `.pdf` and/or `.txt` files.
        recursive: Whether to search subdirectories recursively. Defaults to ``False``.

    Returns:
        A deterministically sorted list of non-empty LangChain ``Document`` objects.

    Raises:
        FileNotFoundError: If ``directory_path`` does not exist.
        NotADirectoryError: If ``directory_path`` is not a directory.
    """
    directory = Path(directory_path)
    if not directory.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")
    if not directory.is_dir():
        raise NotADirectoryError(f"Expected a directory path, got: {directory}")

    candidates = directory.rglob("*") if recursive else directory.iterdir()
    files = sorted(
        (
            path
            for path in candidates
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        ),
        key=lambda path: (path.name, str(path)),
    )

    documents: list[Document] = []
    total_skipped = 0
    for file_path in files:
        file_docs, skipped = _load_single_file(file_path)
        documents.extend(file_docs)
        total_skipped += skipped

    if total_skipped > 0:
        logger.warning(
            "Skipped %d empty document(s) while loading directory '%s'.",
            total_skipped,
            directory,
        )
    logger.info(
        "Loaded %d document(s) from %d file(s) in '%s' (skipped %d empty).",
        len(documents),
        len(files),
        directory,
        total_skipped,
    )
    return documents
