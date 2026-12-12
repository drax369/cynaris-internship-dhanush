"""Unit tests for src.ingestion.document_loader."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
from langchain_core.documents import Document

from src.ingestion.document_loader import load_document, load_documents


def _escape_pdf_text(text: str) -> str:
    """Escape special characters for a PDF literal string."""
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _build_pdf_bytes(pages: list[str]) -> bytes:
    """Build a minimal, valid PDF document containing one page per entry in ``pages``."""
    objects: list[bytes] = []

    page_obj_ids = [4 + idx * 2 for idx in range(len(pages))]
    kids_ref = " ".join(f"{obj_id} 0 R" for obj_id in page_obj_ids)

    # 1: Catalog, 2: Pages, 3: Helvetica font
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids_ref}] /Count {len(pages)} >>".encode("ascii"))
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    for idx, page_text in enumerate(pages):
        page_id = 4 + idx * 2
        content_id = page_id + 1
        objects.append(
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>"
            ).encode("ascii")
        )
        if page_text:
            stream_data = f"BT /F1 12 Tf 72 720 Td ({_escape_pdf_text(page_text)}) Tj ET".encode(
                "latin-1"
            )
        else:
            stream_data = b""
        objects.append(
            f"<< /Length {len(stream_data)} >>\nstream\n".encode("ascii")
            + stream_data
            + b"\nendstream"
        )

    chunks = [b"%PDF-1.4\n"]
    offsets = [0]
    current_offset = len(chunks[0])

    for obj_num, body in enumerate(objects, start=1):
        offsets.append(current_offset)
        entry = f"{obj_num} 0 obj\n".encode("ascii") + body + b"\nendobj\n"
        chunks.append(entry)
        current_offset += len(entry)

    xref_offset = current_offset
    xref_lines = [f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii")]
    for offset in offsets[1:]:
        xref_lines.append(f"{offset:010d} 00000 n \n".encode("ascii"))

    trailer = (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n"
    ).encode("ascii")

    return b"".join(chunks + xref_lines + [trailer])


def _write_pdf(path: Path, pages: list[str]) -> Path:
    """Write a temporary PDF file with the given per-page text strings."""
    path.write_bytes(_build_pdf_bytes(pages))
    return path


def test_load_txt_document_and_metadata(tmp_path: Path) -> None:
    """Loading a TXT file returns a Document with expected content and metadata."""
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("LangChain and ChromaDB ingestion test.", encoding="utf-8")

    docs = load_document(txt_file)

    assert len(docs) == 1
    assert isinstance(docs[0], Document)
    assert docs[0].page_content == "LangChain and ChromaDB ingestion test."
    assert docs[0].metadata["source"] == str(txt_file)
    assert docs[0].metadata["file_type"] == "txt"


def test_load_pdf_document_and_metadata(tmp_path: Path) -> None:
    """Loading a multi-page PDF preserves page numbers, source, and file_type."""
    pdf_file = _write_pdf(tmp_path / "sample.pdf", ["Page one content", "Page two content"])

    docs = load_document(pdf_file)

    assert len(docs) == 2
    assert "Page one content" in docs[0].page_content
    assert "Page two content" in docs[1].page_content
    assert docs[0].metadata["source"] == str(pdf_file)
    assert docs[0].metadata["file_type"] == "pdf"
    assert docs[0].metadata["page"] == 0
    assert docs[1].metadata["source"] == str(pdf_file)
    assert docs[1].metadata["file_type"] == "pdf"
    assert docs[1].metadata["page"] == 1


def test_unsupported_file_extension_raises(tmp_path: Path) -> None:
    """Unsupported extensions raise a clear ValueError."""
    md_file = tmp_path / "readme.md"
    md_file.write_text("# Unsupported", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported file format"):
        load_document(md_file)


def test_missing_file_and_directory_raise(tmp_path: Path) -> None:
    """Missing file or directory paths raise FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_document(tmp_path / "does_not_exist.txt")

    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path / "missing_dir")


def test_load_documents_mixed_directory_sorted_by_filename(tmp_path: Path) -> None:
    """Mixed PDF/TXT files in a directory load deterministically sorted by filename."""
    file_c = tmp_path / "c_notes.txt"
    file_c.write_text("Third file content", encoding="utf-8")

    file_a = tmp_path / "a_intro.txt"
    file_a.write_text("First file content", encoding="utf-8")

    file_b = _write_pdf(tmp_path / "b_manual.pdf", ["Second file PDF content"])

    ignored = tmp_path / "ignored.json"
    ignored.write_text('{"ignored": true}', encoding="utf-8")

    docs = load_documents(tmp_path)

    assert len(docs) == 3
    assert [doc.metadata["source"] for doc in docs] == [
        str(file_a),
        str(file_b),
        str(file_c),
    ]
    assert [doc.metadata["file_type"] for doc in docs] == ["txt", "pdf", "txt"]
    assert "page" in docs[1].metadata


def test_empty_documents_are_skipped_and_reported(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Empty TXT files and blank PDF pages are skipped and reported in logs."""
    empty_txt = tmp_path / "a_empty.txt"
    empty_txt.write_text("   \n\t  ", encoding="utf-8")

    non_empty_txt = tmp_path / "b_valid.txt"
    non_empty_txt.write_text("Valid text content", encoding="utf-8")

    mixed_pdf = _write_pdf(tmp_path / "c_mixed.pdf", ["", "Non-empty PDF page"])

    with caplog.at_level(logging.WARNING):
        single_empty_docs = load_document(empty_txt)
        assert single_empty_docs == []
        assert "Skipped 1 empty document(s)" in caplog.text

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        dir_docs = load_documents(tmp_path)

    assert len(dir_docs) == 2
    assert [doc.metadata["source"] for doc in dir_docs] == [str(non_empty_txt), str(mixed_pdf)]
    assert dir_docs[1].metadata["page"] == 1
    assert "Skipped 2 empty document(s)" in caplog.text
