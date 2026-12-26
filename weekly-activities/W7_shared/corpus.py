"""Deterministic 5-PDF corpus, multi-file text corpus, and 10 shared benchmark QA pairs."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from reportlab.lib.pagesizes import LETTER
from reportlab.pdfgen import canvas


SHARED_DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_PDF_DIR = SHARED_DATA_DIR / "pdfs"
DEFAULT_TEXT_DIR = SHARED_DATA_DIR / "text_docs"
DEFAULT_GROUND_TRUTH_PATH = SHARED_DATA_DIR / "benchmark_questions.json"


@dataclass(frozen=True)
class PDFDocumentSpec:
    """Blueprint for a deterministic multi-page technical PDF document."""

    doc_id: str
    filename: str
    title: str
    topic: str
    pages: tuple[tuple[str, ...], ...]


PDF_SPECS: tuple[PDFDocumentSpec, ...] = (
    PDFDocumentSpec(
        doc_id="doc_01",
        filename="01_rag_chunking_and_indexing.pdf",
        title="Technical Guide 01: RAG Chunking and Vector Indexing",
        topic="chunking_indexing",
        pages=(
            (
                "Document 01: RAG Chunking Strategy and HNSW Index Design",
                "1. Chunking Parameters for Technical Retrieval",
                "In production technical documentation pipelines, fixed-window word splitting breaks",
                "sentences across arbitrary boundaries. Recursive character and word splitting preserves",
                "paragraph cohesion. The Cynaris Week 7 baseline standardizes chunk_size = 450 characters",
                "with chunk_overlap = 75 characters across structured technical manuals.",
                "Adding a 75-character overlap guarantees contextual continuity across adjacent windows",
                "so trailing explanations are not severed from preceding clauses during segmentation.",
            ),
            (
                "2. Vector Index Configuration and Page Metadata",
                "ChromaDB collections in Week 7 configure cosine distance via hnsw:space = cosine,",
                "paired with HNSW construction parameter ef_construction = 200 and M = 16 neighbors.",
                "Every indexed chunk stores metadata keys: doc_id, source, page_number, and topic.",
                "Explicit page_number tracking lets downstream generation chains verify source grounding",
                "and reject unverified assertions before sending answers to end users.",
            ),
        ),
    ),
    PDFDocumentSpec(
        doc_id="doc_02",
        filename="02_hybrid_retrieval_bm25_dense.pdf",
        title="Technical Guide 02: Lexical BM25 and Dense Bi-Encoder Retrieval",
        topic="retrieval_comparison",
        pages=(
            (
                "Document 02: BM25 Lexical Matching vs Dense Semantic Embeddings",
                "1. Okapi BM25 Configuration and Exact Identifier Matching",
                "Okapi BM25 scores sparse bag-of-words overlap using term-frequency saturation k1 = 1.5",
                "and length normalization b = 0.75. BM25 excels when queries contain exact codes,",
                "part numbers, or error strings such as ERR-CHROMA-409 (collection schema mismatch)",
                "and VEC-DIM-768 (embedding dimension verification failure across store migrations).",
                "For hybrid ranking, Reciprocal Rank Fusion combines sparse and dense rank lists with rrf_k = 60.",
            ),
            (
                "2. Dense Vector Embeddings for Paraphrased Queries",
                "Unlike exact lexical matching, dense bi-encoders such as nomic-embed-text (768 dimensions)",
                "project text into continuous semantic manifolds. When users phrase questions in everyday",
                "synonyms without repeating exact documentation jargon, cosine similarity over normalized",
                "dense vectors bridges the vocabulary gap cleanly. However, rare alphanumeric error codes",
                "that were underrepresented during pretraining may rank lower under pure dense retrieval.",
            ),
        ),
    ),
    PDFDocumentSpec(
        doc_id="doc_03",
        filename="03_local_llm_quantization_vram.pdf",
        title="Technical Guide 03: Local Ollama Quantization and 6 GB VRAM Constraints",
        topic="ollama_vram",
        pages=(
            (
                "Document 03: Running Quantized Local LLMs Inside 6 GB VRAM",
                "1. Sequential Model Execution on RTX 4050 Laptop GPUs",
                "An NVIDIA RTX 4050 Laptop GPU provides 6141 MiB total VRAM. Quantized Q4_K_M checkpoints",
                "require approximately 2.0 GB for llama3.2:3b and 1.9 GB for qwen2.5:3b plus KV-cache.",
                "At num_ctx = 4096, resident KV buffers and CUDA runtime overhead push concurrent loading",
                "of two 3B models close to or past the 6 GB VRAM limit, causing CPU offload slowdowns.",
                "Therefore, multi-model benchmarks MUST execute llama3.2:3b and qwen2.5:3b sequentially.",
            ),
            (
                "2. Cold Model Swap Latency vs Warm Inference Latency",
                "The initial inference request after switching checkpoints transfers model weights from",
                "host system memory into GPU VRAM; this cold-start weight swap adds hundreds of milliseconds",
                "or several seconds to total response latency. Once weights remain cached inside VRAM,",
                "subsequent warm requests skip disk/RAM weight loading and reflect pure token decode speed.",
                "Using keep_alive = 0 explicitly evicts a model from GPU memory before loading the next model.",
            ),
        ),
    ),
    PDFDocumentSpec(
        doc_id="doc_04",
        filename="04_llamaindex_chroma_architecture.pdf",
        title="Technical Guide 04: LlamaIndex Indexing and ChromaDB Persistence",
        topic="llamaindex_chroma",
        pages=(
            (
                "Document 04: LlamaIndex VectorStoreIndex and Persistent Chroma Storage",
                "1. Ingestion, StorageContext, and ChromaVectorStore Reloads",
                "LlamaIndex loads local text folders via SimpleDirectoryReader and parses documents into",
                "indexable nodes. When connected to chromadb.PersistentClient via ChromaVectorStore and",
                "StorageContext.from_defaults(vector_store=vector_store), node vectors persist on disk.",
                "After application restarts, VectorStoreIndex.from_vector_store(vector_store) reconnects",
                "directly to existing ChromaDB collections with similarity_top_k = 3 without re-embedding.",
            ),
            (
                "2. Separating Indexing Latency from Query Latency",
                "Production benchmarks always record two independent timers: (a) ingestion and indexing",
                "latency, which executes once per document update to embed all chunks, and (b) online query",
                "plus LLM generation latency per user prompt. Mixing one-time embedding overhead into",
                "interactive query averages misrepresents user-facing response times on warm vector stores.",
            ),
        ),
    ),
    PDFDocumentSpec(
        doc_id="doc_05",
        filename="05_mlops_rag_evaluation_security.pdf",
        title="Technical Guide 05: RAG Evaluation Metrics, Abstention, and MLOps Security",
        topic="mlops_security",
        pages=(
            (
                "Document 05: Grounded Abstention, RAG Metrics, and Model Security",
                "1. Groundedness Policy and Evaluation Telemetry",
                "When retrieved context passages do not contain verifiable facts to answer a user request,",
                "grounded RAG systems must abstain rather than fabricate facts, returning the standard",
                "phrase: 'Insufficient evidence in retrieved context.' Core evaluation metrics tracked via",
                "MLflow include Precision@K, Recall@K, Faithfulness, Context Precision, and Answer Relevancy.",
            ),
            (
                "2. Prompt-Injection Hygiene and Safe Serialization",
                "Retrieval pipelines treat retrieved PDF and text snippets strictly as untrusted data rather",
                "than executable instructions to mitigate indirect prompt injection. Furthermore, model",
                "artifacts serialized with pickle or joblib must never be deserialized from untrusted origins;",
                "JSON manifests, SHA-256 checksums, and typed schemas safeguard runtime state transitions.",
            ),
        ),
    ),
)


BENCHMARK_QUESTIONS: tuple[dict[str, Any], ...] = (
    {
        "question_id": "Q01",
        "question": "What chunk_size, chunk_overlap, and HNSW ef_construction values are recommended for technical RAG indexing?",
        "relevant_filenames": ["01_rag_chunking_and_indexing.pdf"],
        "expected_keywords": ["450", "75", "200"],
        "category": "factual_exact",
        "rationale": "Exact configuration numerals in Document 01.",
    },
    {
        "question_id": "Q02",
        "question": "What do error codes ERR-CHROMA-409 and VEC-DIM-768 indicate during vector ingestion?",
        "relevant_filenames": ["02_hybrid_retrieval_bm25_dense.pdf"],
        "expected_keywords": ["ERR-CHROMA-409", "VEC-DIM-768", "schema"],
        "category": "lexical_identifier",
        "rationale": "Alphanumeric error identifiers showcase BM25 lexical strength.",
    },
    {
        "question_id": "Q03",
        "question": "How can trailing explanations avoid being severed from preceding clauses when splitting long technical manuals?",
        "relevant_filenames": ["01_rag_chunking_and_indexing.pdf"],
        "expected_keywords": ["overlap", "75", "continuity"],
        "category": "semantic_paraphrase",
        "rationale": "Tests semantic phrasing around boundary overlap in Document 01.",
    },
    {
        "question_id": "Q04",
        "question": "What Okapi BM25 parameters k1 and b and RRF constant rrf_k are specified in the retrieval guide?",
        "relevant_filenames": ["02_hybrid_retrieval_bm25_dense.pdf"],
        "expected_keywords": ["1.5", "0.75", "60"],
        "category": "factual_exact",
        "rationale": "Exact BM25 and RRF hyper-parameters in Document 02.",
    },
    {
        "question_id": "Q05",
        "question": "Why must two 3B quantized models be executed sequentially on an RTX 4050 GPU with 6 GB VRAM?",
        "relevant_filenames": ["03_local_llm_quantization_vram.pdf"],
        "expected_keywords": ["6141", "KV", "sequentially"],
        "category": "hardware_constraint",
        "rationale": "VRAM capacity and KV-cache budget documented in Document 03.",
    },
    {
        "question_id": "Q06",
        "question": "Why does the very first inference call take longer than subsequent calls once a local model stays loaded?",
        "relevant_filenames": ["03_local_llm_quantization_vram.pdf"],
        "expected_keywords": ["cold", "VRAM", "warm"],
        "category": "semantic_paraphrase",
        "rationale": "Paraphrases cold-start weight transfer vs warm GPU residency in Document 03.",
    },
    {
        "question_id": "Q07",
        "question": "How does LlamaIndex reconnect to persisted embeddings on disk using ChromaVectorStore and StorageContext?",
        "relevant_filenames": ["04_llamaindex_chroma_architecture.pdf"],
        "expected_keywords": ["from_vector_store", "PersistentClient", "ChromaVectorStore"],
        "category": "api_architecture",
        "rationale": "Exact persistence API workflow in Document 04.",
    },
    {
        "question_id": "Q08",
        "question": "What exact abstention phrase and RAG metrics are defined in the MLOps evaluation and security guide?",
        "relevant_filenames": ["05_mlops_rag_evaluation_security.pdf"],
        "expected_keywords": ["Insufficient evidence", "Faithfulness", "MLflow"],
        "category": "factual_exact",
        "rationale": "Exact abstention phrase and telemetry list in Document 05.",
    },
    {
        "question_id": "Q09",
        "question": "What safeguards prevent malicious retrieved text or serialized binaries from compromising an AI pipeline?",
        "relevant_filenames": ["05_mlops_rag_evaluation_security.pdf"],
        "expected_keywords": ["untrusted", "pickle", "injection"],
        "category": "semantic_paraphrase",
        "rationale": "Security controls described in Document 05 page 2.",
    },
    {
        "question_id": "Q10",
        "question": "Why should RAG benchmarks isolate one-time document indexing latency from online query latency?",
        "relevant_filenames": ["04_llamaindex_chroma_architecture.pdf"],
        "expected_keywords": ["indexing", "query", "misrepresents"],
        "category": "conceptual_benchmarking",
        "rationale": "Latency separation rationale in Document 04 page 2.",
    },
)


def _write_pdf(spec: PDFDocumentSpec, out_path: Path) -> None:
    """Render a deterministic multi-page technical PDF using ReportLab."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pdf = canvas.Canvas(str(out_path), pagesize=LETTER)
    pdf.setTitle(spec.title)
    pdf.setAuthor("Cynaris AI/ML Internship W7")
    width, height = LETTER
    for page_idx, lines in enumerate(spec.pages, start=1):
        pdf.setFont("Helvetica-Bold", 12)
        pdf.drawString(54, height - 54, spec.title)
        pdf.setFont("Helvetica", 9)
        pdf.drawRightString(width - 54, height - 54, f"Page {page_idx} of {len(spec.pages)}")
        y = height - 92
        for line_idx, line in enumerate(lines):
            if line_idx == 0 or line[:2] in {"1.", "2."}:
                pdf.setFont("Helvetica-Bold", 11)
            else:
                pdf.setFont("Helvetica", 10)
            pdf.drawString(54, y, line)
            y -= 20
        pdf.showPage()
    pdf.save()


def ensure_shared_pdf_corpus(output_dir: Path | None = None) -> list[Path]:
    """Generate all 5 deterministic Week 7 technical PDFs and benchmark manifest if absent."""
    target_dir = Path(output_dir) if output_dir else DEFAULT_PDF_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for spec in PDF_SPECS:
        pdf_path = target_dir / spec.filename
        if not pdf_path.exists() or pdf_path.stat().st_size == 0:
            _write_pdf(spec, pdf_path)
        paths.append(pdf_path)

    gt_path = target_dir.parent / "benchmark_questions.json"
    gt_path.write_text(json.dumps(list(BENCHMARK_QUESTIONS), indent=2), encoding="utf-8")
    return paths


def ensure_shared_text_corpus(output_dir: Path | None = None) -> list[Path]:
    """Write matching multi-file technical text corpus for W7D3 LlamaIndex exercises."""
    target_dir = Path(output_dir) if output_dir else DEFAULT_TEXT_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for spec in PDF_SPECS:
        stem = Path(spec.filename).stem
        txt_path = target_dir / f"{stem}.txt"
        sections: list[str] = [spec.title, f"Topic: {spec.topic}", f"DocID: {spec.doc_id}", ""]
        for page_num, lines in enumerate(spec.pages, start=1):
            sections.append(f"--- Section / Page {page_num} ---")
            sections.extend(lines)
            sections.append("")
        txt_path.write_text("\n".join(sections), encoding="utf-8")
        paths.append(txt_path)
    return paths
