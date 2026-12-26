"""Complete source-grounded Local RAG Q&A engine combining W5D1-W5D4 components cleanly."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

from W5D1.src.ollama_client import OllamaClient, OllamaError
from W5D2.src.prompt_templates import format_untrusted_context, render_prompt
from W5D3.src.pdf_ingestion import PDFIngestionError, create_sample_handbook_pdf, extract_and_chunk_pdf
from W5D3.src.vector_store import ChromaVectorStoreManager, OllamaNomicEmbeddings
from W5D4.src.semantic_search import SemanticSearchService

INSUFFICIENT_CONTEXT_MSG = (
    "Insufficient information in the supplied documents to answer this question reliably."
)

COST_GUIDE_PAGES: List[Dict[str, str]] = [
    {
        "title": "1. Token Counting & Commercial Pricing Governance",
        "body": (
            "Engineering cost audits measure prompt and completion token counts using the tiktoken o200k_base encoding "
            "for GPT-4o class comparisons. The audit formula calculates USD spend per request as "
            "(input_tokens * input_price + output_tokens * output_price) / 1,000,000. All commercial prices must be verified "
            "against official vendor pricing pages with the access date recorded alongside FBIL/RBI USD-to-INR conversion rates."
        ),
    },
    {
        "title": "2. Semantic Caching & Prompt Compression Strategy",
        "body": (
            "Repetitive FAQ traffic bypasses generative decoding by comparing nomic-embed-text query vectors against a "
            "Redis-backed semantic cache with cosine similarity threshold >= 0.92 and a configurable TTL window. For long "
            "retrieved contexts (~2,000 tokens), prompt compression at target rate=0.4 removes low-entropy filler words prior "
            "to inference while auditing answer retention."
        ),
    },
    {
        "title": "3. Privacy-First Model Routing Matrix",
        "body": (
            "Private or compliance-sensitive PDF queries always stay strictly local via Ollama using llama3.2:3b for simple "
            "extractive facts and qwen2.5:3b for structured multi-step synthesis. External paid cloud APIs remain disabled by "
            "default unless explicit API credentials are configured in environment variables."
        ),
    },
]


def create_cost_guide_pdf(output_pdf: Path) -> Path:
    """Create a second reproducible 3-page PDF for multi-document RAG synthesis testing."""
    pdf_path = Path(output_pdf)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    head = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=14, spaceAfter=10)
    body = ParagraphStyle("B2", parent=styles["Normal"], fontSize=11, leading=16)

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=letter,
        leftMargin=0.8 * inch,
        rightMargin=0.8 * inch,
        topMargin=0.8 * inch,
        bottomMargin=0.8 * inch,
        title="Cynaris W5 LLM Cost Optimization Guide",
    )
    story: List[Any] = []
    for idx, page in enumerate(COST_GUIDE_PAGES):
        story.append(Paragraph(page["title"], head))
        story.append(Spacer(1, 6))
        story.append(Paragraph(page["body"], body))
        if idx < len(COST_GUIDE_PAGES) - 1:
            story.append(PageBreak())
    doc.build(story)
    return pdf_path


@dataclass
class RAGAnswer:
    """Structured end-to-end RAG response with citations, latency breakdown, and safety flags."""

    question: str
    answer: str
    model: str
    citations: List[Dict[str, Any]]
    retrieved_chunks: List[Dict[str, Any]]
    grounded_refusal: bool
    retrieval_latency_ms: float
    inference_latency_ms: float
    total_latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    injection_warnings: List[Dict[str, Any]]
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class LocalDocumentQABot:
    """Cumulative local PDF Q&A system backed by persistent ChromaDB and Ollama."""

    def __init__(
        self,
        persist_dir: Path,
        collection_name: str = "cynaris_w5d5_qa",
        default_model: str = "llama3.2:3b",
        embedding_model: str = "nomic-embed-text",
        ollama_base_url: str = "http://127.0.0.1:11434",
        embedding_function: Any = None,
        ollama_client: Optional[OllamaClient] = None,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.collection_name = collection_name
        self.default_model = default_model
        self.ollama = ollama_client or OllamaClient(base_url=ollama_base_url, default_timeout=120.0)
        emb = embedding_function or OllamaNomicEmbeddings(model=embedding_model, base_url=ollama_base_url)
        self.store = ChromaVectorStoreManager(
            persist_dir=self.persist_dir,
            collection_name=self.collection_name,
            embedding_function=emb,
        )
        self.search_service = SemanticSearchService(store_manager=self.store, default_threshold=0.30)

    def close(self) -> None:
        self.store.close()

    def ingest_pdfs(
        self,
        pdf_paths: List[Path],
        category: str = "uploaded_pdf",
        chunk_size: int = 450,
        chunk_overlap: int = 75,
    ) -> Dict[str, Any]:
        """Ingest one or more PDFs safely, skipping duplicates and capturing per-file status."""
        results: List[Dict[str, Any]] = []
        total_added = 0
        total_skipped = 0
        errors: List[str] = []

        for path in pdf_paths:
            p = Path(path)
            try:
                chunks = extract_and_chunk_pdf(
                    p,
                    doc_id=p.stem,
                    category=category,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
                ins = self.store.add_documents(chunks, skip_duplicates=True)
                total_added += ins["added"]
                total_skipped += ins["skipped_duplicates"]
                results.append(
                    {
                        "file": p.name,
                        "status": "ingested",
                        "chunks_extracted": len(chunks),
                        "added": ins["added"],
                        "skipped_duplicates": ins["skipped_duplicates"],
                    }
                )
            except PDFIngestionError as exc:
                err_msg = str(exc)
                errors.append(err_msg)
                results.append({"file": p.name, "status": "error", "error": err_msg})

        return {
            "total_added": total_added,
            "total_skipped": total_skipped,
            "errors": errors,
            "files": results,
            "collection_count": self.store.count(),
        }

    def collection_status(self) -> Dict[str, Any]:
        return self.store.inspect_collection()

    def ask(
        self,
        question: str,
        model: Optional[str] = None,
        top_k: int = 3,
        min_similarity: float = 0.35,
        where: Optional[Dict[str, Any]] = None,
        temperature: float = 0.1,
        max_tokens: int = 260,
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> RAGAnswer:
        """Retrieve relevant PDF chunks, guard untrusted text, infer locally, and return cited answer."""
        t_start = time.perf_counter()
        chosen_model = model or self.default_model
        q_clean = (question or "").strip()
        if not q_clean:
            raise ValueError("Question must not be empty.")

        if self.store.count() == 0:
            total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            return RAGAnswer(
                question=q_clean,
                answer=f"{INSUFFICIENT_CONTEXT_MSG} (Document collection is currently empty; please ingest at least one PDF.)",
                model=chosen_model,
                citations=[],
                retrieved_chunks=[],
                grounded_refusal=True,
                retrieval_latency_ms=0.0,
                inference_latency_ms=0.0,
                total_latency_ms=total_ms,
                prompt_tokens=0,
                completion_tokens=0,
                injection_warnings=[],
            )

        try:
            search_res = self.search_service.search(
                query=q_clean,
                top_k=top_k,
                min_similarity=min_similarity,
                where=where,
            )
        except OllamaError as exc:
            total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            return RAGAnswer(
                question=q_clean,
                answer=f"Embedding/retrieval unavailable: {exc}",
                model=chosen_model,
                citations=[],
                retrieved_chunks=[],
                grounded_refusal=True,
                retrieval_latency_ms=total_ms,
                inference_latency_ms=0.0,
                total_latency_ms=total_ms,
                prompt_tokens=0,
                completion_tokens=0,
                injection_warnings=[],
                error=str(exc),
            )

        retrieval_ms = float(search_res["latency_ms"])
        hits = search_res["results"]

        if not hits:
            total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            return RAGAnswer(
                question=q_clean,
                answer=f"{INSUFFICIENT_CONTEXT_MSG} (No chunks met minimum cosine similarity {min_similarity:.2f}.)",
                model=chosen_model,
                citations=[],
                retrieved_chunks=[],
                grounded_refusal=True,
                retrieval_latency_ms=retrieval_ms,
                inference_latency_ms=0.0,
                total_latency_ms=total_ms,
                prompt_tokens=0,
                completion_tokens=0,
                injection_warnings=[],
            )

        passages = [
            {
                "chunk_id": h["metadata"].get("chunk_id", f"chunk_{idx}"),
                "source": h["metadata"].get("source", "unknown"),
                "page_number": h["metadata"].get("page_number", "N/A"),
                "text": h["text"],
            }
            for idx, h in enumerate(hits, start=1)
        ]
        ctx_str, ctx_meta = format_untrusted_context(passages, max_context_chars=5000)

        history_note = ""
        if chat_history:
            recent = chat_history[-2:]
            lines = [f"- Prior User Q: {t.get('question', '')}" for t in recent if t.get("question")]
            if lines:
                history_note = (
                    "\n\nPrior conversation context (use ONLY for resolving pronouns; still ground all facts strictly inside <untrusted_context>):\n"
                    + "\n".join(lines)
                )

        sys_p, usr_p = render_prompt(
            "rag_qa_assistant",
            {
                "context": ctx_str,
                "question": f"{q_clean}{history_note}",
                "format_hint": "Keep answer accurate, concise, and include exact [Source: <filename>, p.<page>, chunk:<chunk_id>] citations.",
            },
        )

        citations = [
            {
                "source": p["source"],
                "page_number": p["page_number"],
                "chunk_id": p["chunk_id"],
                "cosine_similarity": h["cosine_similarity"],
            }
            for p, h in zip(passages, hits)
        ]

        try:
            llm_resp = self.ollama.generate(
                prompt=usr_p,
                model=chosen_model,
                system_prompt=sys_p,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except OllamaError as exc:
            total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            return RAGAnswer(
                question=q_clean,
                answer=f"Local Ollama inference error: {exc}",
                model=chosen_model,
                citations=citations,
                retrieved_chunks=hits,
                grounded_refusal=True,
                retrieval_latency_ms=retrieval_ms,
                inference_latency_ms=0.0,
                total_latency_ms=total_ms,
                prompt_tokens=0,
                completion_tokens=0,
                injection_warnings=ctx_meta["injection_flags"],
                error=str(exc),
            )

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        low_ans = llm_resp.content.lower()
        refused = (
            "insufficient information" in low_ans
            or "not present in the supplied" in low_ans
            or "cannot determine from the provided" in low_ans
        )

        return RAGAnswer(
            question=q_clean,
            answer=llm_resp.content,
            model=llm_resp.model,
            citations=citations,
            retrieved_chunks=hits,
            grounded_refusal=refused,
            retrieval_latency_ms=retrieval_ms,
            inference_latency_ms=llm_resp.latency_ms,
            total_latency_ms=total_ms,
            prompt_tokens=llm_resp.prompt_tokens,
            completion_tokens=llm_resp.completion_tokens,
            injection_warnings=ctx_meta["injection_flags"],
        )


def ensure_default_w5d5_corpus(w5d5_root: Path) -> List[Path]:
    """Ensure both sample Week 5 PDFs exist under W5D5/data/raw/."""
    raw_dir = Path(w5d5_root) / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    p1 = create_sample_handbook_pdf(raw_dir / "cynaris_rag_handbook.pdf")
    p2 = create_cost_guide_pdf(raw_dir / "llm_cost_optimization_guide.pdf")
    return [p1, p2]
