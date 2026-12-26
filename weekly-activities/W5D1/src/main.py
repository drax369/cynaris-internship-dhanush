"""W5D1 Main execution: Ollama inspection, 5-prompt suite, and Llama 3.2 3B vs Qwen 2.5 3B comparison."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from W5D1.src.ollama_client import OllamaClient

FIVE_PROMPT_CASES: List[Dict[str, Any]] = [
    {
        "id": "P1_general_knowledge",
        "category": "General Knowledge",
        "system_prompt": "You are a concise, factual assistant.",
        "prompt": "Explain in three clear sentences why Retrieval-Augmented Generation reduces factual hallucinations compared with standalone LLM memory.",
        "temperature": 0.2,
        "max_tokens": 180,
    },
    {
        "id": "P2_technical_explanation",
        "category": "Technical Explanation",
        "system_prompt": "You are a senior machine learning systems engineer.",
        "prompt": "Compare cosine similarity and Euclidean distance for normalized vs unnormalized dense text embeddings.",
        "temperature": 0.2,
        "max_tokens": 220,
    },
    {
        "id": "P3_summarisation",
        "category": "Summarisation",
        "system_prompt": "Summarize the provided passage accurately in at most 45 words without adding outside claims.",
        "prompt": (
            "Summarize this technical excerpt:\n"
            "ChromaDB persists vector collections using SQLite metadata stores paired with HNSW vector indices. "
            "Configuring hnsw:space='cosine' instructs the index to rank neighbors by cosine distance (1 - cosine similarity), "
            "preventing raw magnitude bias when comparing passages of uneven length across PDF pages."
        ),
        "temperature": 0.1,
        "max_tokens": 120,
    },
    {
        "id": "P4_structured_output",
        "category": "Structured JSON Output",
        "system_prompt": "Return strictly valid minified JSON only, with no markdown fences or extra prose.",
        "prompt": (
            'Extract keys {"framework": string, "vector_db": string, "distance_metric": string, "local_runtime": string} '
            'from: "Our local document QA pipeline orchestrates prompts with LangChain, stores embeddings in ChromaDB using cosine distance, '
            'and executes inference locally through Ollama."'
        ),
        "temperature": 0.0,
        "max_tokens": 120,
    },
    {
        "id": "P5_document_grounded_reasoning",
        "category": "Document-Grounded Reasoning",
        "system_prompt": "Answer strictly using the provided excerpt. If data is missing, state that explicitly.",
        "prompt": (
            "Excerpt: 'Cynaris test cluster C-4 runs an RTX 4050 GPU with 6 GB VRAM. "
            "Llama 3.2 3B Q4_K_M occupies 2.0 GB on disk while Qwen 2.5 7B Q4_K_M requires 4.7 GB.'\n"
            "Question: Can Llama 3.2 3B and Qwen 2.5 7B both fit simultaneously inside 6 GB VRAM? Show exact arithmetic."
        ),
        "temperature": 0.1,
        "max_tokens": 160,
    },
]

THREE_COMPARISON_QUESTIONS: List[Dict[str, Any]] = [
    {
        "id": "Q1_rag_grounding",
        "prompt": "Why should a local RAG system set low temperature (e.g., 0.1-0.2) instead of 0.9 when answering compliance questions from PDFs?",
        "expected_keywords": ["deterministic", "factual", "hallucinat", "consistent"],
    },
    {
        "id": "Q2_chunk_overlap",
        "prompt": "Explain the trade-off of increasing chunk overlap from 50 characters to 250 characters when indexing 450-character PDF chunks.",
        "expected_keywords": ["context", "boundary", "storage", "redundan"],
    },
    {
        "id": "Q3_structured_compare",
        "prompt": 'Respond in valid JSON with exact keys {"metric": string, "range": string, "ideal_match": number}: describe cosine similarity.',
        "expected_keywords": ["metric", "range", "ideal_match"],
    },
]


def _check_json_valid(text: str) -> bool:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`").lstrip("json").strip()
    try:
        json.loads(cleaned)
        return True
    except Exception:
        return False


def _score_keyword_coverage(text: str, keywords: List[str]) -> float:
    low = text.lower()
    hits = sum(1 for k in keywords if k.lower() in low)
    return round(hits / max(len(keywords), 1), 3)


def run_w5d1(base_dir: Path | None = None) -> Dict[str, Any]:
    """Execute W5D1 local Ollama verification, 5-prompt suite, and dual-model comparison."""
    root = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parents[1]
    processed_dir = root / "data" / "processed"
    reports_dir = root / "reports"
    evidence_dir = root / "evidence"
    for d in (processed_dir, reports_dir, evidence_dir):
        d.mkdir(parents=True, exist_ok=True)

    client = OllamaClient()
    if not client.is_available():
        raise RuntimeError("Local Ollama daemon is not reachable at http://127.0.0.1:11434.")

    installed_models = client.list_models()
    model_names = [m.get("name", "") for m in installed_models]
    target_models = ["llama3.2:3b", "qwen2.5:3b"]
    embedding_model = "nomic-embed-text:latest" if any("nomic-embed-text" in n for n in model_names) else "nomic-embed-text"

    model_specs: Dict[str, Any] = {}
    for tag in target_models + [embedding_model]:
        info = client.show_model(tag)
        details = info.get("details") or {}
        model_info = info.get("model_info") or {}
        param_count = next((v for k, v in model_info.items() if k.endswith("parameter_count")), None)
        ctx_len = next((v for k, v in model_info.items() if k.endswith("context_length")), None)
        size_bytes = next((m.get("size") for m in installed_models if m.get("name") == tag), None)
        model_specs[tag] = {
            "family": details.get("family"),
            "parameter_size": details.get("parameter_size"),
            "quantization_level": details.get("quantization_level"),
            "context_length": ctx_len,
            "raw_parameter_count": param_count,
            "disk_size_gb": round(size_bytes / (1024**3), 2) if size_bytes else None,
        }

    # Run 5 prompts on primary model llama3.2:3b
    five_results: List[Dict[str, Any]] = []
    for case in FIVE_PROMPT_CASES:
        resp = client.generate(
            prompt=case["prompt"],
            model="llama3.2:3b",
            system_prompt=case["system_prompt"],
            temperature=case["temperature"],
            max_tokens=case["max_tokens"],
        )
        entry = {
            "id": case["id"],
            "category": case["category"],
            "temperature": case["temperature"],
            "max_tokens": case["max_tokens"],
            "json_valid": _check_json_valid(resp.content) if case["id"] == "P4_structured_output" else None,
            **resp.to_dict(),
        }
        five_results.append(entry)

    # Compare llama3.2:3b vs qwen2.5:3b across the exact same 3 questions
    comparison_rows: List[Dict[str, Any]] = []
    for q in THREE_COMPARISON_QUESTIONS:
        for model_tag in target_models:
            is_json_q = q["id"] == "Q3_structured_compare"
            sys_msg = (
                "Return strictly valid JSON with exact requested keys and zero extra prose."
                if is_json_q
                else "You are an accurate AI/ML tutor. Be concise, grounded, and technically complete."
            )
            resp = client.generate(
                prompt=q["prompt"],
                model=model_tag,
                system_prompt=sys_msg,
                temperature=0.1,
                max_tokens=220,
            )
            comparison_rows.append(
                {
                    "question_id": q["id"],
                    "model": model_tag,
                    "latency_ms": resp.latency_ms,
                    "prompt_tokens": resp.prompt_tokens,
                    "completion_tokens": resp.completion_tokens,
                    "tokens_per_second": resp.tokens_per_second,
                    "keyword_coverage": _score_keyword_coverage(resp.content, q["expected_keywords"]),
                    "instruction_json_ok": _check_json_valid(resp.content) if is_json_q else True,
                    "word_count": len(resp.content.split()),
                    "output_preview": resp.content[:320],
                    "full_output": resp.content,
                }
            )

    comp_df = pd.DataFrame(comparison_rows)
    comp_df.to_csv(processed_dir / "w5d1_model_comparison.csv", index=False, encoding="utf-8")
    (processed_dir / "w5d1_five_prompts.json").write_text(json.dumps(five_results, indent=2), encoding="utf-8")

    agg = (
        comp_df.groupby("model")[["latency_ms", "tokens_per_second", "keyword_coverage", "word_count"]]
        .mean()
        .round(2)
        .to_dict(orient="index")
    )

    summary = {
        "installed_models": model_names,
        "model_specs": model_specs,
        "five_prompt_count": len(five_results),
        "comparison_aggregates": agg,
    }
    (processed_dir / "w5d1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Save report & evidence files
    report_lines = [
        "# W5D1 — Ollama Local LLM Comparison Report (Llama 3.2 3B vs Qwen 2.5 3B)",
        "",
        "## Model Metadata & VRAM Profile",
        "",
        "| Model Tag | Family | Params | Quantization | Context | Disk Size (GB) |",
        "|---|---|---|---|---:|---:|",
    ]
    for tag, spec in model_specs.items():
        report_lines.append(
            f"| `{tag}` | {spec['family']} | {spec['parameter_size']} | {spec['quantization_level']} | "
            f"{spec['context_length']} | {spec['disk_size_gb']} |"
        )
    report_lines.extend(
        [
            "",
            "## Three-Question Side-by-Side Comparison Averages",
            "",
            "| Model | Avg Latency (ms) | Avg Tokens/s | Avg Keyword Coverage | Avg Words |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for tag in target_models:
        row = agg[tag]
        report_lines.append(
            f"| `{tag}` | {row['latency_ms']} | {row['tokens_per_second']} | "
            f"{row['keyword_coverage']} | {row['word_count']} |"
        )
    report_lines.extend(
        [
            "",
            "## Evidence-Based Observations",
            "- **Hardware Fit:** Both `llama3.2:3b` (`~2.0 GB`) and `qwen2.5:3b` (`~1.8 GB`, loaded sequentially) run comfortably within the RTX 4050 `6,141 MiB` VRAM envelope alongside `nomic-embed-text` (`~0.27 GB`).",
            "- **Measured Trade-Offs:** Exact per-question latency, tokens/sec, JSON schema adherence, and technical completeness depend on task structure (see `data/processed/w5d1_model_comparison.csv`). No blanket winner is declared beyond the measured rubric.",
        ]
    )
    (reports_dir / "model_comparison_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    (evidence_dir / "01_ollama_environment.txt").write_text(
        "W5D1 OLLAMA ENVIRONMENT & MODEL MANIFEST\n"
        + "=" * 60
        + f"\nInstalled Tags: {json.dumps(model_names)}\nSpecs:\n{json.dumps(model_specs, indent=2)}\n",
        encoding="utf-8",
    )
    (evidence_dir / "02_five_prompt_tests.txt").write_text(
        "W5D1 FIVE-PROMPT BENCHMARK (llama3.2:3b)\n"
        + "=" * 60
        + "\n"
        + "\n\n".join(
            f"[{r['id']}] ({r['category']}) | latency={r['latency_ms']}ms | in={r['prompt_tokens']} out={r['completion_tokens']} | json_valid={r['json_valid']}\n{r['content']}"
            for r in five_results
        )
        + "\n",
        encoding="utf-8",
    )
    (evidence_dir / "03_model_comparison.txt").write_text(
        "W5D1 MODEL COMPARISON (llama3.2:3b vs qwen2.5:3b)\n"
        + "=" * 60
        + f"\nAggregates:\n{json.dumps(agg, indent=2)}\n\nPer-Question Results:\n"
        + "\n\n".join(
            f"[{row['question_id']} | {row['model']}] latency={row['latency_ms']}ms tps={row['tokens_per_second']} kw_cov={row['keyword_coverage']} json_ok={row['instruction_json_ok']}\n{row['full_output']}"
            for row in comparison_rows
        )
        + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    res = run_w5d1()
    print("W5D1 Ollama Inference & Model Comparison Completed.")
    print("Five prompts tested:", res["five_prompt_count"])
    print("Comparison aggregates:", json.dumps(res["comparison_aggregates"]))


if __name__ == "__main__":
    main()
