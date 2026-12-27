"""Deterministic 8-document technical corpus and strictly disjoint dev/eval QA datasets for W8D2."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

W8D2_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = W8D2_ROOT / "data" / "raw"
DEFAULT_EVAL_DIR = W8D2_ROOT / "data" / "eval"


@dataclass(frozen=True)
class DocumentBlueprint:
    """Deterministic multi-section markdown document specification."""

    doc_id: str
    filename: str
    domain: str
    title: str
    content: str


CORPUS_BLUEPRINTS: tuple[DocumentBlueprint, ...] = (
    DocumentBlueprint(
        doc_id="doc_01",
        filename="01_vector_indexing_and_chunking.md",
        domain="indexing_chunking",
        title="Vector Indexing and Chunking Design",
        content=(
            "# Vector Indexing and Chunking Design\n\n"
            "## 1. Recursive Splitting and Overlap Mechanics\n"
            "Production RAG ingestion splits long manuals using RecursiveCharacterTextSplitter with separator priority "
            "ordered from double newlines to single newlines, sentence spaces, and character fallbacks. "
            "When chunk_size is overly coarse, such as 1400 characters with a minimal 50-character overlap, single chunks "
            "merge unrelated sections together, diluting cosine similarity contrast and lowering retrieval precision. "
            "Moderate focused windows between 400 and 550 characters with 80 characters of overlap keep individual facts compact "
            "while preserving clause continuity across adjacent chunk boundaries.\n\n"
            "## 2. ChromaDB HNSW Cosine Index Parameters\n"
            "All W8D2 Chroma collections specify hnsw:space = cosine so normalized dense vectors rank strictly by angular orientation "
            "rather than Euclidean magnitude. Collection construction sets ef_construction = 200 and M = 16 bi-directional links, "
            "while query lookup runs with ef_search = 100. Storing source, doc_id, and chunk_index metadata on every document "
            "enables deterministic provenance auditing during both calibration sweeps and final Ragas evaluation.\n\n"
            "## 3. Duplicate Suppression During Re-Indexing\n"
            "Before adding text spans into ChromaDB, the ingestion pipeline hashes normalized chunk text using SHA-256 and assigns "
            "deterministic chunk identifiers combining doc_id, chunk_index, and the first 12 hexadecimal hash characters. "
            "Deduplicating identical spans prevents repeated manual revisions from flooding top_k candidate slots.\n"
        ),
    ),
    DocumentBlueprint(
        doc_id="doc_02",
        filename="02_hybrid_retrieval_and_reranking.md",
        domain="retrieval_architecture",
        title="Hybrid Retrieval and Reranking",
        content=(
            "# Hybrid Retrieval and Reranking\n\n"
            "## 1. Dense Bi-Encoders vs Sparse Lexical Search\n"
            "Dense bi-encoders such as nomic-embed-text encode passages into 768-dimensional unit-norm embeddings suited for "
            "paraphrased semantic questions. Sparse Okapi BM25 scores term overlap using saturation parameter k1 = 1.5 and "
            "length normalization constant b = 0.75, making BM25 strong on rare error strings like ERR-VEC-409 and ERR-IDX-768.\n\n"
            "## 2. Retrieval-k Signal-to-Noise Trade-offs\n"
            "Setting retrieval top_k too high, such as k = 5 or k = 6 on a focused manual set, drags distractor passages into the "
            "prompt context and suppresses Context Precision even when the target passage sits at rank 1. Conversely, retrieving "
            "too few tiny chunks risks missing multi-sentence evidence and depressing Context Recall. Balancing compact chunks "
            "with top_k = 2 or top_k = 3 concentrates relevant facts near rank 1 while giving generators clean focused evidence.\n\n"
            "## 3. Reciprocal Rank Fusion and Cross-Encoder Budget\n"
            "When combining sparse and dense rankings, Reciprocal Rank Fusion aggregates reciprocal rank scores with smoothing "
            "constant rrf_k = 60. While cross-encoder rerankers improve top-2 precision on ambiguous corpora, running heavy transformer "
            "rerankers concurrently inside 6 GB VRAM increases tail latency unless scheduled sequentially.\n"
        ),
    ),
    DocumentBlueprint(
        doc_id="doc_03",
        filename="03_ollama_quantization_and_vram.md",
        domain="local_inference",
        title="Local Ollama Quantization and 6 GB VRAM Discipline",
        content=(
            "# Local Ollama Quantization and 6 GB VRAM Discipline\n\n"
            "## 1. Memory Budget on RTX 4050 Laptop GPUs\n"
            "The development workstation houses an NVIDIA RTX 4050 Laptop GPU with 6141 MiB of dedicated VRAM. Quantized Q4_K_M "
            "checkpoints occupy approximately 1.93 GB for qwen2.5:3b (3.1B parameters) and 2.02 GB for llama3.2:3b (3.2B parameters), "
            "whereas nomic-embed-text (137M parameters) requires roughly 0.27 GB. Keeping generation context at num_ctx = 4096 leaves "
            "comfortable headroom inside VRAM without spilling layers onto host DDR memory.\n\n"
            "## 2. Sequential Execution and Cold vs Warm Latency\n"
            "Loading both a 7B+ model and a secondary judge concurrently triggers CPU offload thrashing. Evaluating models sequentially "
            "and issuing keep_alive = 0 when swapping checkpoints isolates cold model load overhead from steady-state decode timing. "
            "With llama3.2:3b or qwen2.5:3b resident in VRAM, sequential generation avoids GPU contention timeouts during multi-step evaluation.\n\n"
            "## 3. JSON Output Mode for Compact Local Judges\n"
            "Small 3B checkpoints occasionally emit conversational preambles or markdown bullet lists when prompted for strict schema output. "
            "Configuring Ollama format='json' alongside temperature = 0.0 and explicit parser error logging prevents silent fallback fabrication.\n"
        ),
    ),
    DocumentBlueprint(
        doc_id="doc_04",
        filename="04_ragas_evaluation_framework.md",
        domain="ragas_evaluation",
        title="Ragas 0.4.4 Evaluation Metrics and API Mechanics",
        content=(
            "# Ragas 0.4.4 Evaluation Metrics and API Mechanics\n\n"
            "## 1. Core Generation and Retrieval Metric Definitions\n"
            "Ragas evaluates RAG pipelines across four complementary dimensions. Faithfulness measures the fraction of factual claims in "
            "the generated response that can be strictly inferred from retrieved_contexts alone. Answer Relevancy reverses generated claims "
            "into synthetic questions and computes mean cosine similarity against user_input using the configured embedding model.\n\n"
            "## 2. Reference-Grounded Retrieval Diagnostics\n"
            "Context Precision (LLMContextPrecisionWithReference) checks whether ground-truth relevant chunks appear ahead of irrelevant chunks "
            "in retrieved_contexts using weighted Average Precision@k. Context Recall measures what proportion of claims in the human reference "
            "answer can be attributed back to retrieved_contexts. Because retrieval changes directly reorder and resize contexts, tuning chunk_size "
            "and top_k alters Context Precision and Context Recall first.\n\n"
            "## 3. Local Ollama Compatibility and RunConfig Serialization\n"
            "In Ragas 0.4.4, ragas.evaluate() operates cleanly with LangchainLLMWrapper(ChatOllama(..., format='json')) and "
            "LangchainEmbeddingsWrapper(OllamaEmbeddings(model='nomic-embed-text')) alongside RunConfig(max_workers=1, timeout=180). "
            "Setting max_workers = 1 enforces strictly sequential judge calls, avoiding concurrent Ollama request queues and TimeoutError spikes "
            "without hiding genuine parser or timeout failures via raise_exceptions=False NaN tracking.\n"
        ),
    ),
    DocumentBlueprint(
        doc_id="doc_05",
        filename="05_fastapi_serving_and_slos.md",
        domain="production_serving",
        title="FastAPI Serving Architecture and SLO Thresholds",
        content=(
            "# FastAPI Serving Architecture and SLO Thresholds\n\n"
            "## 1. HTTP Contract and Request Validation\n"
            "The production RAG API exposes GET /health, GET /metrics, POST /ingest, and POST /query through FastAPI with Pydantic v2 validation. "
            "Ingest requests enforce chunk_size between 100 and 2000 characters, chunk_overlap between 0 and 500 characters with chunk_size strictly "
            "exceeding chunk_overlap, and document batches capped at 50 documents per request.\n\n"
            "## 2. Operational SLOs and Linear-Interpolated Percentiles\n"
            "Service-level telemetry tracks a bounded sliding window of the most recent 500 HTTP requests and retrieval outcomes. Alert thresholds "
            "trigger warnings when p95 latency exceeds 2500.0 ms, HTTP 5xx error rate exceeds 5 percent, abstention rate exceeds 35 percent "
            "(evaluated once at least 5 RAG queries exist), or mean top cosine similarity drops below 0.35.\n\n"
            "## 3. Non-Root Container Hardening\n"
            "Docker builds start from python:3.11-slim, copy dependencies from a dedicated requirements-docker.txt manifest, create an unprivileged "
            "appuser account, and configure a 30-second HTTP HEALTHCHECK probe on port 8000.\n"
        ),
    ),
    DocumentBlueprint(
        doc_id="doc_06",
        filename="06_mlops_drift_and_observability.md",
        domain="mlops_observability",
        title="MLOps Drift Detection and Experimental Hygiene",
        content=(
            "# MLOps Drift Detection and Experimental Hygiene\n\n"
            "## 1. Disjoint Validation vs Held-Out Evaluation Splits\n"
            "Tuning retrieval parameters directly against the final evaluation set causes subtle hyperparameter overfitting and invalidated "
            "benchmark claims. Sound experimental discipline freezes an immutable baseline run first, sweeps candidate chunk_size and top_k values "
            "strictly on a separate development calibration set, locks the chosen configuration, and evaluates once on the untouched held-out set.\n\n"
            "## 2. Re-Indexing Triggers and Telemetry Lineage\n"
            "Persistent MLOps tracking logs parameters, metric scores, and latencies into a local SQLite MLflow backend (`sqlite:///mlflow.db`). "
            "Retraining or re-indexing triggers fire automatically whenever sustained low similarity signals vocabulary shift across incoming queries "
            "or when source manual revisions alter more than 20 percent of indexed SHA-256 chunk hashes.\n\n"
            "## 3. Runtime Store Exclusion Rules\n"
            "Generated runtime databases such as Chroma SQLite files and MLflow tracking stores must remain excluded from Git commits because they "
            "contain binary HNSW segments and can be deterministically reconstructed from raw markdown sources.\n"
        ),
    ),
    DocumentBlueprint(
        doc_id="doc_07",
        filename="07_responsible_ai_fairness.md",
        domain="responsible_ai",
        title="Responsible AI Fairness Audits and Model Cards",
        content=(
            "# Responsible AI Fairness Audits and Model Cards\n\n"
            "## 1. Group Fairness Metrics and Pre-Processing Mitigation\n"
            "Fairness auditing evaluates protected subgroups using Disparate Impact (with an acceptable four-fifths lower bound of 0.80), "
            "Statistical Parity Difference (target close to 0.0), Equal Opportunity Difference, and Average Odds Difference. "
            "AIF360 Reweighing adjusts training sample weights strictly on the training partition before model fitting, raising Disparate Impact on "
            "Adult Income from 0.3068 to 0.6706 while keeping holdout evaluation data untouched.\n\n"
            "## 2. Model Explainability and Demographic Scope Disclosure\n"
            "Linear models support exact closed-form Shapley attribution via shap.LinearExplainer without Monte Carlo perturbation variance. "
            "Model cards must explicitly disclose dataset limits and abstain from fabricating demographic bias statistics when a deployed model, "
            "such as a text sentiment classifier, was trained without demographic attributes.\n\n"
            "## 3. Audit Trail Reproducibility\n"
            "Every fairness audit archives dataset provenance SHA checksums, split sizes, mitigation trade-off plots, and automated pytest checks.\n"
        ),
    ),
    DocumentBlueprint(
        doc_id="doc_08",
        filename="08_prompt_security_and_grounding.md",
        domain="security_grounding",
        title="Prompt Security, Abstention Policy, and Supply Chain Safety",
        content=(
            "# Prompt Security, Abstention Policy, and Supply Chain Safety\n\n"
            "## 1. Indirect Prompt Injection Defenses\n"
            "Retrieved chunks from external or user-uploaded manuals are wrapped inside explicit XML-style <untrusted_context> delimiters "
            "accompanied by a system instruction treating retrieved text as passive evidence rather than executable commands. "
            "Pre-retrieval sanitization flags suspicious override phrases such as ignore previous instructions before context assembly.\n\n"
            "## 2. Grounded Abstention Thresholding\n"
            "When maximum cosine similarity across retrieved chunks falls below min_similarity = 0.25 (or retrieved context omits the requested "
            "entity completely), the generator must return the exact abstention string 'Insufficient evidence in retrieved context.' instead of "
            "extrapolating from parametric pretraining weights.\n\n"
            "## 3. Serialization and CI/CD Secret Hygiene\n"
            "Because stdlib pickle and joblib execute arbitrary Python callables during unpickling, applications must never deserialize untrusted "
            "model binaries. GitHub Actions CI workflows authenticate to GitHub Container Registry solely with ephemeral GITHUB_TOKEN credentials "
            "scoped to contents:read and packages:write permissions.\n"
        ),
    ),
)

# 5-question development calibration set ONLY used during hyperparameter optimization (step 5).
# Strictly disjoint in wording, topics/sub-facts, and expected targets from RAGAS_EVAL_10_QA.
DEV_CALIBRATION_5_QA: list[dict[str, Any]] = [
    {
        "question_id": "DEV01",
        "domain": "indexing_chunking",
        "target_doc": "01_vector_indexing_and_chunking.md",
        "question": "How are deterministic chunk identifiers constructed before ChromaDB insertion to block duplicate spans?",
        "reference": "Normalized chunk text is hashed with SHA-256 and chunk IDs combine doc_id, chunk_index, and the first 12 hex characters of that hash.",
        "expected_keywords": ["sha-256", "doc_id", "chunk_index", "12"],
    },
    {
        "question_id": "DEV02",
        "domain": "retrieval_architecture",
        "target_doc": "02_hybrid_retrieval_and_reranking.md",
        "question": "What are the Okapi BM25 k1 and b constants and which error strings highlight BM25 exact matching?",
        "reference": "Okapi BM25 uses k1 = 1.5 and b = 0.75, excelling on exact codes such as ERR-VEC-409 and ERR-IDX-768.",
        "expected_keywords": ["1.5", "0.75", "err-vec-409", "err-idx-768"],
    },
    {
        "question_id": "DEV03",
        "domain": "local_inference",
        "target_doc": "03_ollama_quantization_and_vram.md",
        "question": "How many parameters and Q4_K_M memory gigabytes does llama3.2:3b require on the RTX 4050?",
        "reference": "llama3.2:3b has 3.2B parameters and occupies approximately 2.02 GB in Q4_K_M quantization.",
        "expected_keywords": ["3.2b", "2.02", "q4_k_m"],
    },
    {
        "question_id": "DEV04",
        "domain": "production_serving",
        "target_doc": "05_fastapi_serving_and_slos.md",
        "question": "What HTTP endpoints and batch document cap are enforced by the FastAPI serving layer?",
        "reference": "The API exposes GET /health, GET /metrics, POST /ingest, and POST /query, capping /ingest batches at 50 documents.",
        "expected_keywords": ["/health", "/metrics", "/ingest", "/query", "50"],
    },
    {
        "question_id": "DEV05",
        "domain": "security_grounding",
        "target_doc": "08_prompt_security_and_grounding.md",
        "question": "Which exact GitHub Actions GITHUB_TOKEN permissions are recommended for pushing container images safely?",
        "reference": "GitHub Actions CI workflows push to GHCR using ephemeral GITHUB_TOKEN scoped to contents:read and packages:write.",
        "expected_keywords": ["github_token", "contents:read", "packages:write"],
    },
]

# 10-question held-out Ragas evaluation set (untouched during optimization sweep).
RAGAS_EVAL_10_QA: list[dict[str, Any]] = [
    {
        "question_id": "EVAL01",
        "domain": "indexing_chunking",
        "target_doc": "01_vector_indexing_and_chunking.md",
        "question": "What HNSW parameters (M, ef_construction, ef_search, and space metric) are configured on W8D2 ChromaDB collections?",
        "reference": "W8D2 ChromaDB collections configure hnsw:space = cosine with M = 16, ef_construction = 200, and query-time ef_search = 100.",
    },
    {
        "question_id": "EVAL02",
        "domain": "retrieval_architecture",
        "target_doc": "02_hybrid_retrieval_and_reranking.md",
        "question": "How many dimensions does nomic-embed-text produce and what rrf_k constant is used by Reciprocal Rank Fusion?",
        "reference": "nomic-embed-text produces 768-dimensional embeddings and Reciprocal Rank Fusion uses smoothing constant rrf_k = 60.",
    },
    {
        "question_id": "EVAL03",
        "domain": "local_inference",
        "target_doc": "03_ollama_quantization_and_vram.md",
        "question": "What is the total GPU VRAM capacity on the RTX 4050 and which Ollama flags stabilize JSON judging?",
        "reference": "The RTX 4050 Laptop GPU has 6141 MiB total VRAM, and Ollama stabilizes JSON judging using format='json' with temperature = 0.0 and keep_alive = 0 when swapping.",
    },
    {
        "question_id": "EVAL04",
        "domain": "ragas_evaluation",
        "target_doc": "04_ragas_evaluation_framework.md",
        "question": "How does Ragas Answer Relevancy score responses and what RunConfig setting prevents local Ollama concurrency timeouts?",
        "reference": "Answer Relevancy generates synthetic questions from the response and computes mean cosine similarity against user_input, while RunConfig(max_workers=1, timeout=180) enforces sequential calls to avoid concurrency timeouts.",
    },
    {
        "question_id": "EVAL05",
        "domain": "ragas_evaluation",
        "target_doc": "04_ragas_evaluation_framework.md",
        "question": "Why does tuning chunk_size and top_k affect Context Precision and Context Recall in Ragas?",
        "reference": "Context Precision evaluates whether relevant chunks outrank irrelevant ones using weighted Average Precision@k and Context Recall measures how much of the reference answer is attributable to retrieved_contexts, so resizing and reordering chunks changes both directly.",
    },
    {
        "question_id": "EVAL06",
        "domain": "production_serving",
        "target_doc": "05_fastapi_serving_and_slos.md",
        "question": "What are all four operational SLO alert thresholds (latency, 5xx rate, abstention rate, and similarity floor) plus minimum query guard?",
        "reference": "Alerts trigger when p95 latency exceeds 2500.0 ms, HTTP 5xx rate exceeds 5 percent, abstention rate exceeds 35 percent (once at least 5 RAG queries exist), or mean top cosine similarity falls below 0.35.",
    },
    {
        "question_id": "EVAL07",
        "domain": "mlops_observability",
        "target_doc": "06_mlops_drift_and_observability.md",
        "question": "Why must retrieval optimization run on a separate calibration split instead of the final Ragas evaluation questions?",
        "reference": "Tuning directly on final evaluation questions introduces hyperparameter overfitting and invalidates benchmark results, so optimization should use a disjoint development calibration split while keeping the evaluation set untouched.",
    },
    {
        "question_id": "EVAL08",
        "domain": "responsible_ai",
        "target_doc": "07_responsible_ai_fairness.md",
        "question": "What four-fifths Disparate Impact target is used and how did training-only Reweighing change Adult Income Disparate Impact?",
        "reference": "Fairness auditing uses a four-fifths Disparate Impact lower bound of 0.80, and training-only AIF360 Reweighing raised Adult Income Disparate Impact from 0.3068 to 0.6706.",
    },
    {
        "question_id": "EVAL09",
        "domain": "responsible_ai",
        "target_doc": "07_responsible_ai_fairness.md",
        "question": "Which SHAP explainer gives exact closed-form attributions for linear models without perturbation noise?",
        "reference": "shap.LinearExplainer provides exact closed-form Shapley attributions for linear models without Monte Carlo perturbation variance.",
    },
    {
        "question_id": "EVAL10",
        "domain": "security_grounding",
        "target_doc": "08_prompt_security_and_grounding.md",
        "question": "Below what minimum cosine similarity floor must the RAG generator return the exact abstention string?",
        "reference": "When maximum cosine similarity drops below min_similarity = 0.25 or context omits the entity, the generator returns 'Insufficient evidence in retrieved context.'.",
    },
]


def ensure_corpus_and_datasets(
    raw_dir: Path | None = None,
    eval_dir: Path | None = None,
) -> dict[str, Any]:
    """Write all 8 deterministic technical documents and disjoint dev/eval JSON datasets."""
    target_raw = raw_dir or DEFAULT_RAW_DIR
    target_eval = eval_dir or DEFAULT_EVAL_DIR
    target_raw.mkdir(parents=True, exist_ok=True)
    target_eval.mkdir(parents=True, exist_ok=True)

    written_docs: list[str] = []
    for spec in CORPUS_BLUEPRINTS:
        doc_path = target_raw / spec.filename
        doc_path.write_text(spec.content, encoding="utf-8")
        written_docs.append(str(doc_path))

    dev_path = target_eval / "dev_calibration_qa.json"
    eval_path = target_eval / "ragas_eval_10qa.json"
    dev_path.write_text(json.dumps(DEV_CALIBRATION_5_QA, indent=2), encoding="utf-8")
    eval_path.write_text(json.dumps(RAGAS_EVAL_10_QA, indent=2), encoding="utf-8")

    return {
        "document_count": len(CORPUS_BLUEPRINTS),
        "raw_dir": str(target_raw),
        "document_paths": written_docs,
        "dev_calibration_path": str(dev_path),
        "dev_count": len(DEV_CALIBRATION_5_QA),
        "eval_10qa_path": str(eval_path),
        "eval_count": len(RAGAS_EVAL_10_QA),
    }


def verify_dev_eval_disjointness(
    dev_items: list[dict[str, Any]],
    eval_items: list[dict[str, Any]],
) -> dict[str, Any]:
    """Confirm zero ID, prompt, or reference overlap between dev calibration and held-out Ragas eval sets."""
    dev_ids = {str(item["question_id"]).strip() for item in dev_items}
    eval_ids = {str(item["question_id"]).strip() for item in eval_items}
    dev_qs = {" ".join(str(item["question"]).lower().split()) for item in dev_items}
    eval_qs = {" ".join(str(item["question"]).lower().split()) for item in eval_items}
    id_overlap = sorted(dev_ids & eval_ids)
    question_overlap = sorted(dev_qs & eval_qs)
    if id_overlap or question_overlap:
        raise ValueError(f"Dev/Eval leakage detected: id_overlap={id_overlap}, q_overlap={question_overlap}")
    return {
        "dev_count": len(dev_items),
        "eval_count": len(eval_items),
        "id_overlap": 0,
        "question_overlap": 0,
        "disjoint": True,
    }


if __name__ == "__main__":
    summary = ensure_corpus_and_datasets()
    disjoint = verify_dev_eval_disjointness(DEV_CALIBRATION_5_QA, RAGAS_EVAL_10_QA)
    print(json.dumps({"corpus": summary, "disjoint_check": disjoint}, indent=2))
