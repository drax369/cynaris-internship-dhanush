"""W5D5 Main execution: Multi-PDF ingestion, end-to-end RAG evaluation, and persistence verification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from W5D5.src.rag_pipeline import LocalDocumentQABot, ensure_default_w5d5_corpus

W5D5_EVAL_SET: List[Dict[str, Any]] = [
    {
        "id": "QA1_present_single_chunk",
        "type": "present_single_pdf",
        "question": "Which embedding model and vector dimension does the Cynaris handbook use?",
        "expected_keywords": ["nomic-embed-text", "768"],
        "expect_refusal": False,
        "min_similarity": 0.35,
    },
    {
        "id": "QA2_synthesis_multi_pdf",
        "type": "cross_document_synthesis",
        "question": "How do Cynaris RAG chunking security boundaries and the semantic cache threshold work together across the handbook and cost guide?",
        "expected_keywords": ["untrusted_context", "0.92"],
        "expect_refusal": False,
        "min_similarity": 0.30,
    },
    {
        "id": "QA3_absent_out_of_scope",
        "type": "absent_answer",
        "question": "What is Cynaris Solutions' internal payroll tax registration number in Singapore?",
        "expected_keywords": ["insufficient"],
        "expect_refusal": True,
        "min_similarity": 0.45,
    },
    {
        "id": "QA4_ambiguous_query",
        "type": "ambiguous_question",
        "question": "What configuration value should I change to make things better?",
        "expected_keywords": [],
        "expect_refusal": False,
        "min_similarity": 0.35,
    },
]


def run_w5d5(base_dir: Path | None = None, model: str = "llama3.2:3b") -> Dict[str, Any]:
    """Execute end-to-end W5D5 multi-PDF ingestion, persistence restart test, and RAG evaluation."""
    root = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parents[1]
    chroma_dir = root / "data" / "chroma_store"
    processed_dir = root / "data" / "processed"
    reports_dir = root / "reports"
    evidence_dir = root / "evidence"
    for d in (chroma_dir, processed_dir, reports_dir, evidence_dir):
        d.mkdir(parents=True, exist_ok=True)

    pdfs = ensure_default_w5d5_corpus(root)

    bot = LocalDocumentQABot(persist_dir=chroma_dir, collection_name="cynaris_w5d5_qa", default_model=model)
    try:
        # Clean start so runs are reproducible
        existing_ids = bot.store.vectorstore._collection.get(include=[]).get("ids") or []
        if existing_ids:
            bot.store.delete_documents(existing_ids)

        ingest1 = bot.ingest_pdfs(pdfs, category="w5_reference")
        ingest_dup = bot.ingest_pdfs(pdfs, category="w5_reference")
    finally:
        bot.close()

    # Reopen from disk to prove collection persistence across restarts
    bot_reopened = LocalDocumentQABot(persist_dir=chroma_dir, collection_name="cynaris_w5d5_qa", default_model=model)
    try:
        status = bot_reopened.collection_status()
        eval_rows: List[Dict[str, Any]] = []
        for item in W5D5_EVAL_SET:
            ans = bot_reopened.ask(
                question=item["question"],
                model=model,
                top_k=3,
                min_similarity=item["min_similarity"],
                temperature=0.1,
            )
            low = ans.answer.lower()
            kw_hits = (
                sum(1 for kw in item["expected_keywords"] if kw.lower() in low)
                if item["expected_keywords"]
                else None
            )
            kw_total = len(item["expected_keywords"])
            has_citation = bool(ans.citations) and (
                "[" in ans.answer or any(c["source"] in ans.answer for c in ans.citations)
            )
            eval_rows.append(
                {
                    "id": item["id"],
                    "type": item["type"],
                    "question": item["question"],
                    "expect_refusal": item["expect_refusal"],
                    "grounded_refusal": ans.grounded_refusal,
                    "refusal_match": (ans.grounded_refusal == item["expect_refusal"]) if item["expect_refusal"] else True,
                    "has_citation": has_citation if not ans.grounded_refusal else None,
                    "keyword_hits": f"{kw_hits}/{kw_total}" if kw_hits is not None else "N/A (ambiguous)",
                    "retrieval_latency_ms": ans.retrieval_latency_ms,
                    "inference_latency_ms": ans.inference_latency_ms,
                    "total_latency_ms": ans.total_latency_ms,
                    "prompt_tokens": ans.prompt_tokens,
                    "completion_tokens": ans.completion_tokens,
                    "citations": ans.citations,
                    "answer": ans.answer,
                }
            )

        pd.DataFrame(
            [{k: v for k, v in r.items() if k not in ("citations", "answer")} for r in eval_rows]
        ).to_csv(processed_dir / "w5d5_eval_results.csv", index=False, encoding="utf-8")
        (processed_dir / "w5d5_eval_full.json").write_text(
            json.dumps(
                {
                    "ingest_initial": ingest1,
                    "ingest_duplicate_check": ingest_dup,
                    "persisted_collection_status": status,
                    "evaluations": eval_rows,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        report_lines = [
            "# W5D5 — End-to-End Local Q&A Bot Evaluation Report",
            "",
            f"- **Model:** `{model}` | **Embedding:** `nomic-embed-text` (`{status['embedding_dimension']}-D` cosine)",
            f"- **Multi-PDF Persistence:** `{ingest1['total_added']}` chunks ingested across `2` PDFs; duplicate pass skipped `{ingest_dup['total_skipped']}`; reopened collection count verified at `{status['count']}`.",
            "",
            "## Evaluation Results",
            "",
            "| Query ID | Type | Refusal Expected / Actual | Citations | Keywords | Latency (ms) |",
            "|---|---|---|---|---|---:|",
        ]
        for r in eval_rows:
            report_lines.append(
                f"| `{r['id']}` | {r['type']} | {r['expect_refusal']} / {r['grounded_refusal']} | "
                f"{r['has_citation']} | {r['keyword_hits']} | {r['total_latency_ms']} |"
            )
        (reports_dir / "rag_qa_evaluation.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

        (evidence_dir / "01_ingestion_and_persistence.txt").write_text(
            "W5D5 MULTI-PDF INGESTION & RESTART PERSISTENCE\n"
            + "=" * 64
            + f"\nInitial Ingest:\n{json.dumps(ingest1, indent=2)}\n"
            + f"\nDuplicate Resubmission:\n{json.dumps(ingest_dup, indent=2)}\n"
            + f"\nReopened Collection Status:\n{json.dumps(status, indent=2)}\n",
            encoding="utf-8",
        )
        (evidence_dir / "02_rag_qa_evaluation.txt").write_text(
            "W5D5 END-TO-END SOURCE-GROUNDED Q&A EVALUATION\n"
            + "=" * 64
            + "\n"
            + "\n\n".join(
                f"[{r['id']}] ({r['type']}) | total={r['total_latency_ms']}ms | refusal={r['grounded_refusal']} | kw={r['keyword_hits']}\n"
                f"Q: {r['question']}\nA: {r['answer']}\nCitations: {json.dumps(r['citations'])}"
                for r in eval_rows
            )
            + "\n",
            encoding="utf-8",
        )
        return {"status": status, "evaluations": eval_rows}
    finally:
        bot_reopened.close()


def main() -> None:
    res = run_w5d5()
    print("W5D5 Local Q&A Evaluation Completed. Persisted chunks:", res["status"]["count"])


if __name__ == "__main__":
    main()
