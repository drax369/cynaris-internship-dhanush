"""Streaming document ingestion and deterministic chunking for PDF, TXT, and Markdown."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


class IngestionError(ValueError):
    """Raised when an input document is unsupported, empty, oversized, or corrupted."""


@dataclass(frozen=True)
class DocumentChunk:
    """Single traceable chunk derived from an ingested source document."""

    chunk_id: str
    doc_id: str
    source: str
    file_type: str
    page_or_section: str
    chunk_index: int
    content_hash: str
    text: str

    def to_metadata(self) -> dict[str, str | int]:
        return {
            "doc_id": self.doc_id,
            "source": self.source,
            "file_type": self.file_type,
            "page_or_section": self.page_or_section,
            "chunk_index": self.chunk_index,
            "content_hash": self.content_hash,
        }


@dataclass(frozen=True)
class IngestedDocument:
    """Parsed document container holding metadata and extracted chunks."""

    doc_id: str
    source: str
    file_type: str
    sha256: str
    size_bytes: int
    chunks: list[DocumentChunk]


def compute_file_sha256(path: Path, block_size: int = 65536) -> str:
    """Compute SHA-256 hex digest using bounded streaming blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(block_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _normalize_whitespace(text: str) -> str:
    lines = [" ".join(line.split()) for line in text.replace("\r\n", "\n").split("\n")]
    return "\n".join(line for line in lines if line).strip()


def _chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    cleaned = _normalize_whitespace(text)
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    step = max(1, chunk_size - chunk_overlap)
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        if end < len(cleaned):
            # Prefer clean word/sentence boundary when splitting mid-paragraph.
            split_pos = cleaned.rfind(" ", start + int(chunk_size * 0.55), end)
            if split_pos > start:
                end = split_pos
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(cleaned):
            break
        start = max(start + 1, end - chunk_overlap)
        if len(cleaned) - start <= chunk_overlap and chunks:
            tail = cleaned[start:].strip()
            if tail and tail not in chunks[-1]:
                chunks.append(tail)
            break
        if step <= 0:
            break
    return chunks


def _iter_pdf_segments(path: Path) -> Iterator[tuple[str, str]]:
    try:
        reader = PdfReader(str(path))
    except Exception as exc:
        raise IngestionError(f"Unable to read PDF '{path.name}': {exc}") from exc
    if not reader.pages:
        raise IngestionError(f"PDF '{path.name}' contains 0 pages.")
    for idx, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception as exc:
            raise IngestionError(f"Failed extracting text from '{path.name}' page {idx}: {exc}") from exc
        if text.strip():
            yield f"p.{idx}", text


def _iter_text_segments(path: Path, is_markdown: bool) -> Iterator[tuple[str, str]]:
    current_section = "Section: Overview" if is_markdown else "Body"
    buffer: list[str] = []
    buffer_chars = 0
    flush_threshold = 3000

    try:
        with path.open("r", encoding="utf-8", errors="strict") as handle:
            for raw_line in handle:
                stripped = raw_line.strip()
                if is_markdown and stripped.startswith("#"):
                    heading = stripped.lstrip("#").strip() or "Untitled Section"
                    if buffer:
                        yield current_section, "\n".join(buffer)
                        buffer = []
                        buffer_chars = 0
                    current_section = f"Sec: {heading[:48]}"
                buffer.append(raw_line.rstrip("\n"))
                buffer_chars += len(raw_line)
                if buffer_chars >= flush_threshold and not stripped:
                    yield current_section, "\n".join(buffer)
                    buffer = []
                    buffer_chars = 0
    except UnicodeDecodeError as exc:
        raise IngestionError(f"File '{path.name}' is not valid UTF-8 text: {exc}") from exc
    except OSError as exc:
        raise IngestionError(f"Unable to read '{path.name}': {exc}") from exc

    if buffer:
        text = "\n".join(buffer).strip()
        if text:
            yield current_section, text


def ingest_document(
    path: Path,
    *,
    chunk_size: int = 750,
    chunk_overlap: int = 120,
    max_upload_mb: int = 25,
) -> IngestedDocument:
    """Validate, stream-parse, and chunk a PDF, TXT, or Markdown document."""
    doc_path = Path(path)
    if not doc_path.exists() or not doc_path.is_file():
        raise IngestionError(f"Document does not exist: {doc_path}")

    ext = doc_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise IngestionError(f"Unsupported file format '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")

    size_bytes = doc_path.stat().st_size
    if size_bytes == 0:
        raise IngestionError(f"Document '{doc_path.name}' is empty (0 bytes).")
    if size_bytes > max_upload_mb * 1024 * 1024:
        raise IngestionError(f"Document '{doc_path.name}' exceeds {max_upload_mb} MB limit.")

    sha256 = compute_file_sha256(doc_path)
    doc_id = f"{doc_path.stem[:32]}_{sha256[:10]}"

    if ext == ".pdf":
        segments = _iter_pdf_segments(doc_path)
        file_type = "pdf"
    elif ext == ".md":
        segments = _iter_text_segments(doc_path, is_markdown=True)
        file_type = "md"
    else:
        segments = _iter_text_segments(doc_path, is_markdown=False)
        file_type = "txt"

    chunks: list[DocumentChunk] = []
    seen_chunk_hashes: set[str] = set()
    chunk_idx = 0
    for loc_label, seg_text in segments:
        for piece in _chunk_text(seg_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap):
            c_hash = hashlib.sha256(piece.encode("utf-8")).hexdigest()[:16]
            if c_hash in seen_chunk_hashes:
                continue
            seen_chunk_hashes.add(c_hash)
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{sha256[:12]}_c{chunk_idx:04d}",
                    doc_id=doc_id,
                    source=doc_path.name,
                    file_type=file_type,
                    page_or_section=loc_label,
                    chunk_index=chunk_idx,
                    content_hash=c_hash,
                    text=piece,
                )
            )
            chunk_idx += 1

    if not chunks:
        raise IngestionError(f"Document '{doc_path.name}' yielded zero readable text chunks.")

    return IngestedDocument(
        doc_id=doc_id,
        source=doc_path.name,
        file_type=file_type,
        sha256=sha256,
        size_bytes=size_bytes,
        chunks=chunks,
    )
