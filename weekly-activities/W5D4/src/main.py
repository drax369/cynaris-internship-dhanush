"""W5D4 Main execution: Semantic search benchmark, P@K/R@K/MRR evaluation, and irrelevant-query test."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from W5D3.src.vector_store import ChromaVectorStoreManager, OllamaNomicEmbeddings
from W5D4.src.semantic_search import RetrievalEvalCase, SemanticSearchService, evaluate_retrieval_suite

EVALUATION_DATASET: List[RetrievalEvalCase] = [
    RetrievalEvalCase(
        query_id="E1_semantic_paraphrase_gpu",
        query="What happens if too many heavy language models are loaded onto limited graphics memory simultaneously?",
        expected_doc_ids=["doc_06", "handbook_v1"],
        category_filter="ollama_runtime",
        query_type="paraphrase_no_exact_keywords",
    ),
    RetrievalEvalCase(
        query_id="E2_semantic_paraphrase_direction",
        query="How can angular similarity avoid rewarding longer passages unfairly over brief answers?",
        expected_doc_ids=["doc_08", "handbook_v1"],
        category_filter="chromadb_vectors",
        query_type="paraphrase_no_exact_keywords",
    ),
    RetrievalEvalCase(
        query_id="E3_semantic_paraphrase_security",
        query="How do we stop malicious instructions hidden inside uploaded PDFs from hijacking assistant behavior?",
        expected_doc_ids=["doc_17", "handbook_v1"],
        category_filter="rag_engineering",
        query_type="paraphrase_no_exact_keywords",
    ),
    RetrievalEvalCase(
        query_id="E4_semantic_paraphrase_cache",
        query="Reusing stored answers when a fresh user prompt means virtually the same thing as an older query",
        expected_doc_ids=["doc_20", "doc_21"],
        category_filter="cost_optimization",
        query_type="paraphrase_no_exact_keywords",
    ),
    RetrievalEvalCase(
        query_id="E5_semantic_paraphrase_refusal",
        query="What should the chatbot reply if retrieved evidence scores poorly and lacks the requested fact?",
        expected_doc_ids=["doc_18", "handbook_v1"],
        category_filter="rag_engineering",
        query_type="paraphrase_no_exact_keywords",
    ),
    RetrievalEvalCase(
        query_id="E6_irrelevant_out_of_domain",
        query="How do I bake a sourdough brioche loaf with French butter at home?",
        expected_doc_ids=[],
        category_filter=None,
        query_type="irrelevant_query",
    ),
]


def run_w5d4(base_dir: Path | None = None) -> Dict[str, Any]:
    """Run W5D4 retrieval evaluation against W5D3 persistent ChromaDB collection."""
    root = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parents[1]
    w5d3_chroma = root.parent / "W5D3" / "data" / "chroma_store"
    data_dir = root / "data"
    raw_dir = data_dir / "raw"
    processed_dir = data_dir / "processed"
    reports_dir = root / "reports"
    evidence_dir = root / "evidence"
    for d in (raw_dir, processed_dir, reports_dir, evidence_dir):
        d.mkdir(parents=True, exist_ok=True)

    eval_records = [
        {
            "query_id": c.query_id,
            "query": c.query,
            "expected_doc_ids": c.expected_doc_ids,
            "category_filter": c.category_filter,
            "query_type": c.query_type,
        }
        for c in EVALUATION_DATASET
    ]
    (raw_dir / "retrieval_eval_dataset.json").write_text(json.dumps(eval_records, indent=2), encoding="utf-8")

    emb = OllamaNomicEmbeddings(model="nomic-embed-text")
    store = ChromaVectorStoreManager(persist_dir=w5d3_chroma, collection_name="cynaris_w5_docs", embedding_function=emb)
    try:
        if store.count() == 0:
            raise RuntimeError("W5D3 ChromaDB collection is empty. Run W5D3 before W5D4.")

        service = SemanticSearchService(store_manager=store, default_threshold=0.45)
        eval_summary = evaluate_retrieval_suite(service, EVALUATION_DATASET, k=3, min_similarity=0.45)

        (processed_dir / "w5d4_retrieval_metrics.json").write_text(json.dumps(eval_summary, indent=2), encoding="utf-8")
        pd.DataFrame(eval_summary["per_query"]).to_csv(
            processed_dir / "w5d4_per_query_results.csv", index=False, encoding="utf-8"
        )

        # Representative non-keyword search example inspection
        non_kw_demo = service.search(
            "Keep private enterprise records strictly on-device without hitting cloud billing",
            top_k=3,
            min_similarity=0.40,
        )
        irrelevant_demo = service.search(
            "Baking chocolate souffles in a convection oven",
            top_k=3,
            min_similarity=0.55,
        )

        report_lines = [
            "# W5D4 — Semantic Search Retrieval Evaluation Report",
            "",
            f"Evaluated `{eval_summary['evaluated_queries']}` benchmark queries (`top_k=3`, `min_similarity=0.45`) against persisted W5D3 ChromaDB (`{store.count()}` chunks).",
            "",
            "## Unfiltered vs Metadata-Filtered Macro Retrieval Metrics (Positive Queries n=5)",
            "",
            "| Retrieval Mode | Mean Precision@3 | Mean Recall@3 | Mean MRR |",
            "|---|---:|---:|---:|",
            f"| Unfiltered Cosine | {eval_summary['unfiltered_macro']['precision_at_k']} | {eval_summary['unfiltered_macro']['recall_at_k']} | {eval_summary['unfiltered_macro']['mrr']} |",
            f"| Metadata-Filtered (`where=category`) | {eval_summary['filtered_macro']['precision_at_k']} | {eval_summary['filtered_macro']['recall_at_k']} | {eval_summary['filtered_macro']['mrr']} |",
            "",
            "## Out-of-Domain Irrelevant Query Check",
            f"- Query: `Baking chocolate souffles...` (`min_similarity=0.55`) -> Returned `{irrelevant_demo['returned_count']}` chunks (out of `{irrelevant_demo['raw_candidate_count']}` raw top-k candidates).",
            "",
            "## Documented Limitations of Embedding Retrieval",
            "- Bi-encoder dense vectors (`nomic-embed-text`) compress passages into single 768-D vectors, which can blur exact numeric constants (`450`, `0.92`, exact IDs) or rank topically adjacent background docs ahead of narrow constraints unless filtered or paired with lexical matching.",
            "- Very short queries lack disambiguating signal, requiring a calibrated similarity floor (`min_similarity`) so out-of-domain queries do not pull irrelevant filler into prompts.",
        ]
        (reports_dir / "retrieval_evaluation_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

        (evidence_dir / "01_retrieval_metrics.txt").write_text(
            "W5D4 SEMANTIC SEARCH BENCHMARK (UNFILTERED vs METADATA-FILTERED)\n"
            + "=" * 64
            + f"\n{json.dumps(eval_summary, indent=2)}\n",
            encoding="utf-8",
        )
        (evidence_dir / "02_search_examples.txt").write_text(
            "W5D4 REPRESENTATIVE SEARCH EXAMPLES & THRESHOLD GUARD\n"
            + "=" * 64
            + f"\nParaphrase Non-Keyword Search:\n{json.dumps(non_kw_demo, indent=2)}\n"
            + f"\nIrrelevant Query Guard (threshold=0.55):\n{json.dumps(irrelevant_demo, indent=2)}\n",
            encoding="utf-8",
        )
        return eval_summary
    finally:
        store.close()


def main() -> None:
    res = run_w5d4()
    print("W5D4 Semantic Search Evaluation Completed.")
    print("Unfiltered Macro:", res["unfiltered_macro"])
    print("Filtered Macro:  ", res["filtered_macro"])


if __name__ == "__main__":
    main()
