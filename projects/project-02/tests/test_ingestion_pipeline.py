"""End-to-end tests for src.ingestion.ingestion_pipeline using mocked embeddings."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from src.ingestion.ingestion_pipeline import ingest_directory
from src.retrieval.vector_store import VectorStore


class _MockEmbeddingModel:
    """Deterministic keyword-based embedding mock (no model downloads)."""

    _KEYWORDS = ("rag", "chroma", "langchain", "pdf", "chunk", "policy")

    def _encode(self, text: str) -> list[float]:
        lowered = text.lower()
        vec = [1.0 if kw in lowered else 0.0 for kw in self._KEYWORDS]
        vec.append(0.1)
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._encode(text)


def _write_pdf(path: Path, pages: list[str]) -> Path:
    """Create a minimal valid PDF fixture with one page per text entry."""
    objects: list[bytes] = []
    page_ids = [4 + idx * 2 for idx in range(len(pages))]
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)

    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode("ascii"))
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    for idx, page_text in enumerate(pages):
        content_id = 5 + idx * 2
        objects.append(
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>"
            ).encode("ascii")
        )
        escaped = page_text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1") if page_text else b""
        objects.append(
            f"<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"\nendstream"
        )

    chunks = [b"%PDF-1.4\n"]
    offsets = [0]
    offset = len(chunks[0])
    for obj_num, body in enumerate(objects, start=1):
        offsets.append(offset)
        part = f"{obj_num} 0 obj\n".encode("ascii") + body + b"\nendobj\n"
        chunks.append(part)
        offset += len(part)

    xref_offset = offset
    xref = [f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii")]
    xref.extend(f"{pos:010d} 00000 n \n".encode("ascii") for pos in offsets[1:])
    trailer = (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n"
    ).encode("ascii")
    path.write_bytes(b"".join(chunks + xref + [trailer]))
    return path


def _make_store(tmp_path: Path, name: str = "pipeline_test") -> VectorStore:
    return VectorStore(
        embedding_model=_MockEmbeddingModel(),  # type: ignore[arg-type]
        collection_name=name,
        persist_directory=tmp_path / "chroma_db",
    )


def test_ingest_txt_documents_end_to_end(tmp_path: Path) -> None:
    """TXT files are loaded, split into expected chunks, and indexed in ChromaDB."""
    docs_dir = tmp_path / "raw"
    docs_dir.mkdir()
    txt_file = docs_dir / "guide.txt"
    txt_file.write_text(" ".join(f"langchain_word_{i}" for i in range(40)), encoding="utf-8")

    store = _make_store(tmp_path, "txt_pipeline")
    summary = ingest_directory(docs_dir, store, chunk_size=120, chunk_overlap=20)

    assert summary["files_processed"] == 1
    assert summary["documents_loaded"] == 1
    assert summary["chunks_created"] > 1
    assert summary["chunks_added"] == summary["chunks_created"]
    assert summary["collection_count"] == summary["chunks_created"]

    results = store.similarity_search("langchain", k=2)
    assert len(results) == 2
    assert results[0].metadata["source"] == str(txt_file)
    assert results[0].metadata["file_type"] == "txt"
    assert "chunk_index" in results[0].metadata


def test_ingest_mixed_pdf_and_txt_preserves_metadata(tmp_path: Path) -> None:
    """Mixed PDF and TXT documents preserve source, file_type, page, and chunk_index."""
    docs_dir = tmp_path / "raw"
    docs_dir.mkdir()
    txt_file = docs_dir / "a_notes.txt"
    txt_file.write_text("ChromaDB stores vector embeddings for fast retrieval.", encoding="utf-8")
    pdf_file = _write_pdf(
        docs_dir / "b_policy.pdf",
        ["RAG policy page zero", " ".join(f"policy_clause_{i}" for i in range(30))],
    )

    store = _make_store(tmp_path, "mixed_pipeline")
    summary = ingest_directory(docs_dir, store, chunk_size=100, chunk_overlap=20)

    assert summary["files_processed"] == 2
    assert summary["documents_loaded"] == 3
    assert summary["chunks_created"] >= 4
    assert summary["chunks_added"] == summary["chunks_created"]
    assert summary["collection_count"] == summary["chunks_created"]

    pdf_hits = store.similarity_search("policy", k=summary["collection_count"])
    pdf_chunks = [doc for doc in pdf_hits if doc.metadata.get("source") == str(pdf_file)]
    assert len(pdf_chunks) >= 2
    assert all(doc.metadata["file_type"] == "pdf" for doc in pdf_chunks)
    assert {doc.metadata["page"] for doc in pdf_chunks} == {0, 1}
    assert sorted(doc.metadata["chunk_index"] for doc in pdf_chunks) == list(range(len(pdf_chunks)))


def test_empty_directory_is_handled_gracefully(tmp_path: Path) -> None:
    """An empty directory returns zeroed counts without modifying the VectorStore."""
    empty_dir = tmp_path / "empty_raw"
    empty_dir.mkdir()

    store = _make_store(tmp_path, "empty_dir")
    summary = ingest_directory(empty_dir, store, chunk_size=200, chunk_overlap=50)

    assert summary == {
        "files_processed": 0,
        "documents_loaded": 0,
        "chunks_created": 0,
        "chunks_added": 0,
        "collection_count": 0,
    }


def test_missing_directory_raises_file_not_found(tmp_path: Path) -> None:
    """Missing input directory raises FileNotFoundError."""
    store = _make_store(tmp_path, "missing_dir")
    with pytest.raises(FileNotFoundError):
        ingest_directory(tmp_path / "does_not_exist", store)


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [(0, 0), (-50, 0), (100, -1), (100, 100), (100, 150)],
)
def test_invalid_chunk_parameters_raise_value_error(
    tmp_path: Path,
    chunk_size: int,
    chunk_overlap: int,
) -> None:
    """Invalid chunk_size or chunk_overlap raises ValueError."""
    docs_dir = tmp_path / "raw"
    docs_dir.mkdir()
    (docs_dir / "sample.txt").write_text("Some sample content.", encoding="utf-8")

    store = _make_store(tmp_path, "invalid_params")
    with pytest.raises(ValueError):
        ingest_directory(docs_dir, store, chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def test_repeated_ingestion_does_not_increase_collection_count(tmp_path: Path) -> None:
    """Re-running ingest_directory on unchanged files does not duplicate vectors."""
    docs_dir = tmp_path / "raw"
    docs_dir.mkdir()
    (docs_dir / "doc.txt").write_text("RAG chunking and ChromaDB indexing.", encoding="utf-8")
    _write_pdf(docs_dir / "manual.pdf", ["PDF ingestion test content."])

    store = _make_store(tmp_path, "repeat_ingest")

    first = ingest_directory(docs_dir, store, chunk_size=200, chunk_overlap=40)
    second = ingest_directory(docs_dir, store, chunk_size=200, chunk_overlap=40)

    assert first["chunks_created"] == 2
    assert first["chunks_added"] == 2
    assert first["collection_count"] == 2

    assert second["files_processed"] == 2
    assert second["documents_loaded"] == 2
    assert second["chunks_created"] == 2
    assert second["chunks_added"] == 0
    assert second["collection_count"] == first["collection_count"]
