"""Deterministic 5-PDF technical corpus and 10-question BM25-vs-Dense benchmark for W8D3."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from reportlab.lib.pagesizes import LETTER
from reportlab.pdfgen import canvas

from W8D3.src.config import DEFAULT_PDF_DIR, DEFAULT_PROCESSED_DIR


@dataclass(frozen=True)
class PDFDocBlueprint:
    """Deterministic multi-page PDF document blueprint."""

    doc_id: str
    filename: str
    title: str
    topic: str
    pages: tuple[tuple[str, ...], ...]


W8D3_PDF_BLUEPRINTS: tuple[PDFDocBlueprint, ...] = (
    PDFDocBlueprint(
        doc_id="pdf_01",
        filename="01_redis_semantic_caching.pdf",
        title="Guide 01: Redis Semantic Caching and Stampede Control",
        topic="caching",
        pages=(
            (
                "Guide 01: Redis Semantic Caching Architecture",
                "Semantic caches match incoming normalized embeddings against stored prompt vectors.",
                "Cynaris production caches enforce cosine threshold = 0.92 and entry TTL = 3600 seconds.",
                "Eviction uses allkeys-lru under a strict 512 MB maxmemory cap to prevent OOM stalls.",
                "When stale cache locks collide across workers, error code ERR-CACHE-304 is raised.",
            ),
            (
                "Cache Stampede Protection and Hit Telemetry",
                "Single-flight mutex locking guarantees only one downstream LLM call regenerates an",
                "expired key while concurrent identical queries await the refreshed payload cleanly.",
                "Serving cached completions bypasses GPU token decoding and avoids commercial API fees.",
            ),
        ),
    ),
    PDFDocBlueprint(
        doc_id="pdf_02",
        filename="02_hnsw_vector_indexing.pdf",
        title="Guide 02: HNSW Vector Graphs and Distance Geometry",
        topic="vector_indexing",
        pages=(
            (
                "Guide 02: Hierarchical Navigable Small World (HNSW) Indexing",
                "HNSW builds multi-layer proximity graphs connecting nearest neighbors via M = 16 edges",
                "and construction queue depth ef_construction = 200 with search depth ef_search = 100.",
                "Using cosine distance ranks passages by normalized angular direction rather than magnitude.",
                "Schema mismatches between index dim and query vectors trigger fault VEC-INDEX-512.",
            ),
            (
                "Dimensional Alignment and Metadata Filtering",
                "Every collection using nomic-embed-text produces 768-dimensional unit-norm coordinates.",
                "Metadata tags (doc_id, source, topic) restrict vector lookup before similarity ranking",
                "without corrupting recall across unrelated product manuals or stale revisions.",
            ),
        ),
    ),
    PDFDocBlueprint(
        doc_id="pdf_03",
        filename="03_gguf_quantization_vram.pdf",
        title="Guide 03: GGUF Weight Compression and Local GPU Memory",
        topic="quantization",
        pages=(
            (
                "Guide 03: GGUF Bit-Width Trade-offs and RTX 4050 Limits",
                "An RTX 4050 Laptop GPU exposes 6141 MiB total VRAM. Quantized Q4_K_M models shrink",
                "weights roughly 4x compared to FP16 while preserving downstream factual accuracy.",
                "Moving a model between host RAM and GPU video memory causes the initial cold latency",
                "spike; keeping only one 3B checkpoint resident at a time avoids host PCIe spilling.",
            ),
            (
                "Context Window Sizing and Sequential Model Swaps",
                "Raising num_ctx past 4096 expands KV-cache allocations proportionally across attention",
                "heads and attention layers. Issuing keep_alive = 0 evicts inactive weights deterministically.",
            ),
        ),
    ),
    PDFDocBlueprint(
        doc_id="pdf_04",
        filename="04_fastapi_serving_resilience.pdf",
        title="Guide 04: FastAPI Microservice Lifespan and Backoff",
        topic="serving",
        pages=(
            (
                "Guide 04: ASGI Production Serving and Circuit Breakers",
                "FastAPI applications initialize vector stores and connection pools in lifespan context",
                "managers rather than module-import side effects. Health endpoints report dependency",
                "reachability while latency trackers trigger alerts if p95 exceeds 2500.0 ms.",
                "Upstream model saturation maps cleanly to retryable status fault HTTP-503-BACKOFF.",
            ),
            (
                "Railway Container Portability and Non-Root Images",
                "Cloud PaaS containers bind dynamically to the injected PORT environment variable on host",
                "0.0.0.0 and drop root privileges via unprivileged appuser accounts.",
            ),
        ),
    ),
    PDFDocBlueprint(
        doc_id="pdf_05",
        filename="05_lexical_dense_evaluation_security.pdf",
        title="Guide 05: Lexical vs Dense Retrieval and Prompt Safety",
        topic="evaluation_security",
        pages=(
            (
                "Guide 05: Sparse Okapi BM25 vs Dense Embedding Retrieval",
                "Sparse BM25 relies on inverted word overlap with term saturation k1 = 1.5 and length",
                "normalization b = 0.75, yielding sub-millisecond lookups on exact error tokens.",
                "When user phrasing relies on conceptual synonyms instead of shared documentation words,",
                "dense vector neighborhoods bridge vocabulary gaps cleanly where lexical match fails.",
            ),
            (
                "Grounded Refusal and Deserialization Hardening",
                "When retrieved passages omit the target fact, readers must reply 'Insufficient evidence",
                "in retrieved context.'. Deserializing untrusted pickle files raises security alert SEC-DESER-901.",
            ),
        ),
    ),
)


BENCHMARK_10_QUESTIONS: tuple[dict[str, Any], ...] = (
    {
        "query_id": "Q01",
        "category": "exact_identifier",
        "question": "What triggers ERR-CACHE-304 and what Redis eviction policy is used?",
        "relevant_docs": ["01_redis_semantic_caching.pdf"],
        "reference_answer": "ERR-CACHE-304 is raised on stale cache lock collisions across workers; Redis uses allkeys-lru under a 512 MB maxmemory cap.",
        "expected_terms": ["lock", "allkeys-lru", "512"],
    },
    {
        "query_id": "Q02",
        "category": "factual_lookup",
        "question": "What cosine threshold and entry TTL does the semantic cache enforce?",
        "relevant_docs": ["01_redis_semantic_caching.pdf"],
        "reference_answer": "The semantic cache enforces cosine threshold 0.92 and TTL 3600 seconds.",
        "expected_terms": ["0.92", "3600"],
    },
    {
        "query_id": "Q03",
        "category": "exact_identifier",
        "question": "What does fault VEC-INDEX-512 indicate in HNSW vector indexing?",
        "relevant_docs": ["02_hnsw_vector_indexing.pdf"],
        "reference_answer": "VEC-INDEX-512 indicates a schema mismatch between index dimension and query vector dimensions.",
        "expected_terms": ["schema", "mismatch", "dimension"],
    },
    {
        "query_id": "Q04",
        "category": "factual_lookup",
        "question": "Which HNSW parameters (M, ef_construction, ef_search) are configured for cosine graphs?",
        "relevant_docs": ["02_hnsw_vector_indexing.pdf"],
        "reference_answer": "HNSW configures M = 16, ef_construction = 200, and ef_search = 100.",
        "expected_terms": ["16", "200", "100"],
    },
    {
        "query_id": "Q05",
        "category": "paraphrased_semantic",
        "question": "Why does cold-booting weights from system RAM over PCIe delay the very first reply on a 6 GB laptop card?",
        "relevant_docs": ["03_gguf_quantization_vram.pdf"],
        "reference_answer": "Moving quantized weights between host system RAM and the 6141 MiB RTX 4050 VRAM causes the initial latency spike, and concurrent models trigger PCIe spilling.",
        "expected_terms": ["vram", "6141", "ram"],
    },
    {
        "query_id": "Q06",
        "category": "factual_lookup",
        "question": "How much does Q4_K_M quantization shrink weights relative to FP16 and what flag evicts idle models?",
        "relevant_docs": ["03_gguf_quantization_vram.pdf"],
        "reference_answer": "Q4_K_M shrinks weights roughly 4x compared to FP16, and keep_alive = 0 evicts inactive models deterministically.",
        "expected_terms": ["4x", "keep_alive"],
    },
    {
        "query_id": "Q07",
        "category": "exact_identifier",
        "question": "What triggers HTTP-503-BACKOFF and above what p95 threshold do FastAPI latency alerts fire?",
        "relevant_docs": ["04_fastapi_serving_resilience.pdf"],
        "reference_answer": "Upstream model saturation triggers retryable HTTP-503-BACKOFF; latency alerts trigger above 2500.0 ms p95.",
        "expected_terms": ["saturation", "2500"],
    },
    {
        "query_id": "Q08",
        "category": "paraphrased_semantic",
        "question": "How should cloud PaaS containers bind network sockets and avoid privileged container execution?",
        "relevant_docs": ["04_fastapi_serving_resilience.pdf"],
        "reference_answer": "PaaS containers bind dynamically to the injected PORT environment variable on host 0.0.0.0 and drop root privileges via appuser.",
        "expected_terms": ["port", "0.0.0.0", "appuser"],
    },
    {
        "query_id": "Q09",
        "category": "paraphrased_semantic",
        "question": "How do semantic geometry systems overcome vocabulary gaps when everyday phrasing omits exact documentation words?",
        "relevant_docs": ["05_lexical_dense_evaluation_security.pdf", "02_hnsw_vector_indexing.pdf"],
        "reference_answer": "Dense vector neighborhoods bridge conceptual vocabulary gaps cleanly when everyday phrasing lacks shared literal words, whereas BM25 relies on inverted word overlap.",
        "expected_terms": ["dense", "vocabulary"],
    },
    {
        "query_id": "Q10",
        "category": "exact_identifier",
        "question": "What security alert is raised by untrusted binary deserialization (SEC-DESER-901) and what phrase signals missing evidence?",
        "relevant_docs": ["05_lexical_dense_evaluation_security.pdf"],
        "reference_answer": "Deserializing untrusted pickle files raises SEC-DESER-901; missing evidence uses 'Insufficient evidence in retrieved context.'.",
        "expected_terms": ["pickle", "insufficient evidence"],
    },
)


def _render_pdf(path: Path, title: str, pages: tuple[tuple[str, ...], ...]) -> None:
    c = canvas.Canvas(str(path), pagesize=LETTER)
    for page_num, lines in enumerate(pages, start=1):
        c.setFont("Helvetica-Bold", 13)
        c.drawString(56, 740, title)
        c.setFont("Helvetica", 9.5)
        c.drawString(56, 722, f"Cynaris W8D3 Applied Engineering Reference | Page {page_num} of {len(pages)}")
        y = 690
        c.setFont("Helvetica", 11)
        for line in lines:
            c.drawString(56, y, line)
            y -= 20
        c.showPage()
    c.save()


def ensure_w8d3_pdf_corpus(pdf_dir: Path | None = None, processed_dir: Path | None = None) -> list[Path]:
    """Generate the 5 reproducible W8D3 PDF manuals and archive the fixed 10-QA benchmark."""
    target_pdf = Path(pdf_dir or DEFAULT_PDF_DIR)
    target_proc = Path(processed_dir or DEFAULT_PROCESSED_DIR)
    target_pdf.mkdir(parents=True, exist_ok=True)
    target_proc.mkdir(parents=True, exist_ok=True)

    paths: list[Path] = []
    for bp in W8D3_PDF_BLUEPRINTS:
        out_path = target_pdf / bp.filename
        _render_pdf(out_path, bp.title, bp.pages)
        paths.append(out_path)

    qa_path = target_proc / "w8d3_10_questions.json"
    qa_path.write_text(json.dumps(list(BENCHMARK_10_QUESTIONS), indent=2), encoding="utf-8")
    return paths
