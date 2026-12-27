"""Curated sample research corpus builder (PDF, Markdown, and TXT) for W8D5."""

from __future__ import annotations

from pathlib import Path

from reportlab.lib.pagesizes import LETTER
from reportlab.pdfgen import canvas

from W8D5.src.config import DEFAULT_SAMPLE_DOCS_DIR


def _write_pdf(dest: Path, title: str, pages: tuple[tuple[str, ...], ...]) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    pdf = canvas.Canvas(str(dest), pagesize=LETTER)
    _, height = LETTER
    for page_idx, lines in enumerate(pages, start=1):
        pdf.setFont("Helvetica-Bold", 13)
        pdf.drawString(54, height - 56, title if page_idx == 1 else f"{title} (Page {page_idx})")
        pdf.setFont("Helvetica", 10.5)
        y = height - 88
        for line in lines:
            pdf.drawString(54, y, line)
            y -= 18
        pdf.showPage()
    pdf.save()


def ensure_sample_corpus_files(sample_dir: Path | None = None) -> list[Path]:
    """Create deterministic PDF, Markdown, and TXT research documents if missing."""
    out_dir = Path(sample_dir or DEFAULT_SAMPLE_DOCS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    pdf_path = out_dir / "01_hybrid_rag_rrf_architecture.pdf"
    if not pdf_path.exists():
        _write_pdf(
            pdf_path,
            "Hybrid RAG Architecture with Reciprocal Rank Fusion (RRF)",
            pages=(
                (
                    "Local research assistants combine dense semantic embeddings with sparse lexical matching.",
                    "ChromaDB computes cosine similarity using 768-dimensional vectors from nomic-embed-text.",
                    "Okapi BM25 scores exact rare symbols, error identifiers, and acronyms with k1 = 1.5 and b = 0.75.",
                    "Reciprocal Rank Fusion (RRF) merges ranked lists using parameter rrf_k = 60 to balance agreement.",
                ),
                (
                    "Failure Code HYB-RRF-101 and Chunk Provenance",
                    "If dense and sparse candidate pools diverge without normalized content_hash deduplication,",
                    "diagnostic event HYB-RRF-101 flags duplicate overlapping passages prior to context budgeting.",
                    "Every chunk records source filename, file_type, page_or_section, chunk_index, and sha256 metadata.",
                ),
            ),
        )

    md_path = out_dir / "02_local_persistence_dedup_guide.md"
    if not md_path.exists():
        md_path.write_text(
            "# Local Knowledge Persistence and Deduplication\n\n"
            "## SHA-256 Document Fingerprinting\n"
            "Before computing local embeddings, the ingestion layer streams documents in 64 KB blocks\n"
            "to derive a deterministic SHA-256 digest. Re-uploading an unmodified document hits\n"
            "kb_manifest.json and skips duplicate vectorization with duplicate_skipped = true.\n\n"
            "## Restart Survival and Document Deletion\n"
            "Vector embeddings persist in ChromaDB (PersistentClient) alongside bm25_index.json on disk.\n"
            "Removing a document deletes its chunks atomically from both ChromaDB and BM25 using doc_id.\n",
            encoding="utf-8",
        )

    txt_path = out_dir / "03_security_abstention_protocols.txt"
    if not txt_path.exists():
        txt_path.write_text(
            "Local AI Research Assistant Security & Grounded Abstention Standard\n\n"
            "1. Prompt-Injection Defense:\n"
            "All retrieved document passages are scanned for instruction-hijacking directives such as\n"
            "'ignore previous instructions' or system-tag spoofing (<|im_start|>). Passages are wrapped\n"
            "inside <untrusted_passage> delimiters so the local LLM treats them strictly as reference data.\n\n"
            "2. Honest Abstention Policy:\n"
            "When top dense cosine similarity falls below min_dense_similarity = 0.50 and no strong BM25\n"
            "match exists (min_bm25_fallback_score = 2.25), the assistant must abstain explicitly with:\n"
            "'Insufficient evidence in retrieved context.' rather than fabricating external facts.\n\n"
            "3. Zero-Cloud Inference Compliance:\n"
            "Embeddings (nomic-embed-text) and chat synthesis (llama3.2:3b) execute strictly via 127.0.0.1:11434.\n",
            encoding="utf-8",
        )

    return [pdf_path, md_path, txt_path]
