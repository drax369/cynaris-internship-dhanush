"""PDF text extraction, cleaning, metadata assignment, and reproducible sample PDF fixture creation."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Dict, List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

from .vector_store import compute_content_hash


class PDFIngestionError(ValueError):
    """Raised when a PDF is missing, empty, unreadable, or lacks extractable text."""


HANDBOOK_PAGES: List[Dict[str, Any]] = [
    {
        "title": "1. Cynaris W5 Local RAG Architecture & Runtime Envelope",
        "body": (
            "The Cynaris Week 5 reference Retrieval-Augmented Generation (RAG) platform runs completely locally on an "
            "NVIDIA RTX 4050 Laptop GPU equipped with 6,141 MiB VRAM. Primary inference alternates sequentially between "
            "llama3.2:3b (2.0 GB, Q4_K_M quantization, 131,072 context length) and qwen2.5:3b (Q4_K_M) through the local "
            "Ollama HTTP runtime at port 11434. Document embeddings use nomic-embed-text (768 dimensions) consistently across "
            "document ingestion and query execution. Storing embeddings inside ChromaDB with hnsw:space set to 'cosine' removes "
            "vector norm distortion and ensures ranked cosine distance equals 1 minus cosine similarity."
        ),
    },
    {
        "title": "2. PDF Chunking Policy, Metadata Schema & Prompt Security",
        "body": (
            "Ingested PDF documents undergo whitespace normalization and control-character stripping before splitting. "
            "Standard chunking uses RecursiveCharacterTextSplitter with chunk_size=450 characters and chunk_overlap=75 "
            "characters along Markdown and paragraph boundaries. Every persisted chunk carries mandatory provenance metadata: "
            "doc_id, source filename, category, 1-indexed page_number, chunk_id, and a 16-character SHA-256 content_hash. "
            "To mitigate indirect prompt injection embedded inside uploaded PDFs, all retrieved text must be wrapped inside "
            "<untrusted_context> delimiters and strictly separated from system-level instructions."
        ),
    },
    {
        "title": "3. Grounded Answering Policy & Semantic Cache Controls",
        "body": (
            "The RAG Quality Policy requires every factual claim in a response to cite at least one retrieved source chunk "
            "using [Source: <filename>, p.<page>, chunk:<chunk_id>]. If retrieved top-3 chunks have cosine similarity below "
            "the active threshold or omit the requested fact, the model must respond with an explicit refusal stating that the "
            "available context is insufficient rather than extrapolating from parametric weights. Semantic caching embeds "
            "incoming queries with nomic-embed-text and serves cached answers strictly when cosine similarity is >= 0.92 "
            "within the configured Time-To-Live window."
        ),
    },
    {
        "title": "4. Model Routing Rules & LLM Cost Governance",
        "body": (
            "Default routing keeps all private, sensitive, or short-context queries inside the local Ollama daemon to "
            "preserve confidentiality and zero marginal API billing. Simple verified queries hit the Redis/in-memory semantic "
            "cache first; cache misses route factual lookups to llama3.2:3b and structured code or multi-hop synthesis queries "
            "to qwen2.5:3b. External paid API endpoints remain disabled by default unless an explicit environment API key is "
            "supplied. Prompt compression experiments measure token reduction at target rate=0.4 and log USD and INR audit figures."
        ),
    },
]


def create_sample_handbook_pdf(output_pdf: Path) -> Path:
    """Create a reproducible 4-page Cynaris W5 technical reference PDF with verified page numbers."""
    pdf_path = Path(output_pdf)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    head_style = ParagraphStyle("H", parent=styles["Heading2"], fontSize=14, spaceAfter=10)
    body_style = ParagraphStyle("B", parent=styles["Normal"], fontSize=11, leading=16)

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=letter,
        leftMargin=0.8 * inch,
        rightMargin=0.8 * inch,
        topMargin=0.8 * inch,
        bottomMargin=0.8 * inch,
        title="Cynaris W5 Local RAG Reference Handbook",
    )
    story: List[Any] = []
    for idx, page in enumerate(HANDBOOK_PAGES):
        story.append(Paragraph(page["title"], head_style))
        story.append(Spacer(1, 6))
        story.append(Paragraph(page["body"], body_style))
        if idx < len(HANDBOOK_PAGES) - 1:
            story.append(PageBreak())
    doc.build(story)
    return pdf_path


def clean_extracted_text(text: str) -> str:
    """Normalize PDF page text while preserving readable sentence spacing."""
    cleaned = text.replace("\x00", " ")
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def extract_and_chunk_pdf(
    pdf_path: Path,
    doc_id: Optional[str] = None,
    category: str = "rag_handbook",
    chunk_size: int = 450,
    chunk_overlap: int = 75,
    max_file_bytes: int = 25 * 1024 * 1024,
) -> List[Document]:
    """Validate, extract text per page, clean, and chunk PDF with exact provenance metadata."""
    path = Path(pdf_path)
    if not path.exists() or not path.is_file():
        raise PDFIngestionError(f"PDF file does not exist: {path}")
    size = path.stat().st_size
    if size == 0:
        raise PDFIngestionError(f"PDF file is empty (0 bytes): {path.name}")
    if size > max_file_bytes:
        raise PDFIngestionError(f"PDF exceeds size limit ({size} > {max_file_bytes} bytes): {path.name}")

    try:
        reader = PdfReader(str(path))
    except Exception as exc:
        raise PDFIngestionError(f"Corrupted or unreadable PDF '{path.name}': {exc}") from exc

    if len(reader.pages) == 0:
        raise PDFIngestionError(f"PDF has zero pages: {path.name}")

    base_doc_id = doc_id or path.stem
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=int(chunk_size),
        chunk_overlap=int(chunk_overlap),
        separators=["\n\n", "\n", ". ", " "],
    )

    chunks: List[Document] = []
    for page_idx, page in enumerate(reader.pages, start=1):
        raw_page_text = page.extract_text() or ""
        cleaned = clean_extracted_text(raw_page_text)
        if not cleaned:
            continue
        split_texts = splitter.split_text(cleaned)
        for c_idx, chunk_text in enumerate(split_texts, start=1):
            c_hash = compute_content_hash(chunk_text, path.name, page_idx)
            chunk_id = f"{base_doc_id}_p{page_idx}_c{c_idx}_{c_hash[:6]}"
            chunks.append(
                Document(
                    page_content=chunk_text,
                    metadata={
                        "doc_id": base_doc_id,
                        "source": path.name,
                        "category": category,
                        "page_number": page_idx,
                        "chunk_id": chunk_id,
                        "content_hash": c_hash,
                    },
                )
            )

    if not chunks:
        raise PDFIngestionError(f"No extractable text found in PDF '{path.name}'.")
    return chunks
