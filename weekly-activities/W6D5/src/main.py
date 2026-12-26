"""W6D5 Main execution: Integrated Document Chatbot + multi-turn follow-up + shared W6 checks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from W6D1.src.chains import run_five_chain_inputs
from W6D1.src.llm_config import is_ollama_online
from W6D2.src.conversation_manager import MultiSessionMemoryEvaluator
from W6D3.src.react_agent import run_w6d3_react_suite
from W6D5.src.chatbot import DocumentChatbotService, prepare_default_w6d5_pdfs


def run_w6d5(base_dir: Path | None = None, model: str | None = None) -> Dict[str, Any]:
    """Run W6D5 end-to-end chatbot, follow-up QA, out-of-scope refusal, and repeated day checks."""
    root = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parents[1]
    proc_dir = root / "data" / "processed"
    reports_dir = root / "reports"
    evidence_dir = root / "evidence"
    chroma_dir = root / "data" / "chroma_store"
    for d in (proc_dir, reports_dir, evidence_dir, chroma_dir):
        d.mkdir(parents=True, exist_ok=True)

    if not is_ollama_online():
        raise RuntimeError("Local Ollama daemon unreachable at configured base_url.")

    pdfs = prepare_default_w6d5_pdfs(root / "data" / "raw")
    bot = DocumentChatbotService(persist_dir=chroma_dir, collection_name="cynaris_w6d5_chatbot", model_name=model or "llama3.2:3b")
    try:
        bot.rag.reset_collection()
        ingest_initial = bot.ingest_pdfs(pdfs, category="w6_pdf_guide")
        ingest_dup = bot.ingest_pdfs(pdfs, category="w6_pdf_guide")

        # Turn 1: Primary PDF question
        q1 = "What embedding model, vector dimension, and hnsw:space does the Week 6 guide specify?"
        a1 = bot.ask_document(q1, session_id="w6d5_eval", top_k=3, min_similarity=0.35)

        # Turn 2: Context-dependent follow-up question referring to "that guide"
        q2 = "What chunk_size and chunk_overlap does that guide recommend?"
        a2 = bot.ask_document(q2, session_id="w6d5_eval", top_k=3, min_similarity=0.35)

        # Turn 3: Out-of-scope absent fact -> explicit insufficient context refusal
        q3 = "What is Cynaris Solutions' quarterly server electricity bill in Tokyo?"
        a3 = bot.ask_document(q3, session_id="w6d5_eval", top_k=3, min_similarity=0.50)

        # Shared verification of W6 repeated requirements using shared modules cleanly
        five_chains = run_five_chain_inputs(bot.llm)
        five_turn_mem = MultiSessionMemoryEvaluator(bot.llm).run_five_turn_retention_check(session_id="w6d5_mem_check")
        react_suite = run_w6d3_react_suite(bot.llm)

        payload = {
            "model": bot.model_name,
            "ingest_initial": ingest_initial,
            "ingest_duplicate": ingest_dup,
            "chatbot_qa_turns": [a1, a2, a3],
            "shared_five_chain_count": len(five_chains),
            "shared_five_turn_recall": five_turn_mem["mean_followup_recall"],
            "shared_agent_task_count": len(react_suite["agent_tasks"]),
        }
        (proc_dir / "w6d5_execution.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

        (reports_dir / "w6d5_chatbot_report.md").write_text(
            "\n".join(
                [
                    "# W6D5 Report - Integrated Document Chatbot",
                    "",
                    f"- **Model:** `{bot.model_name}` | **Persisted Chunks:** `{ingest_initial['collection_count']}` (Duplicate Pass Skipped: `{ingest_dup['total_skipped']}`)",
                    f"- **Turn 1 Citations:** `{len(a1['citations'])}` | **Turn 2 Follow-Up Citations:** `{len(a2['citations'])}` | **Turn 3 Absent Refusal:** `{a3['grounded_refusal']}`",
                    f"- **Shared Validation:** `{len(five_chains)}` chains, `{five_turn_mem['turn_count']}`-turn memory (`recall={five_turn_mem['mean_followup_recall']}`), `{len(react_suite['agent_tasks'])}` ReAct agent tasks.",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        (evidence_dir / "01_chatbot_rag_followup_qa.txt").write_text(
            "W6D5 INTEGRATED DOCUMENT CHATBOT RAG & FOLLOW-UP MEMORY\n"
            + "=" * 68
            + f"\nIngest: {json.dumps(ingest_initial)} | Dup Check: {json.dumps(ingest_dup)}\n\n"
            + "\n\n".join(
                f"[Turn {idx} | refusal={a['grounded_refusal']} | citations={len(a['citations'])}]\nQ: {a['question']}\nA: {a['answer']}\nSources: {json.dumps(a['citations'])}"
                for idx, a in enumerate([a1, a2, a3], start=1)
            )
            + "\n",
            encoding="utf-8",
        )
        (evidence_dir / "02_shared_chains_memory_agent_check.txt").write_text(
            "W6D5 SHARED VERIFICATION (5 CHAINS + 5-TURN MEMORY + 3 AGENT TASKS)\n"
            + "=" * 68
            + f"\nFive Chain Count: {len(five_chains)}\n"
            + f"Five-Turn Follow-up Recall: {five_turn_mem['mean_followup_recall']}\n"
            + f"ReAct Agent Tasks: {json.dumps([{'id': t['id'], 'tools': t['tools_called']} for t in react_suite['agent_tasks']], indent=2)}\n",
            encoding="utf-8",
        )
        return payload
    finally:
        bot.close()


def main() -> None:
    res = run_w6d5()
    turns = res["chatbot_qa_turns"]
    print(
        f"W6D5 Completed -> chunks={res['ingest_initial']['collection_count']}, "
        f"turn1_cite={len(turns[0]['citations'])}, turn2_cite={len(turns[1]['citations'])}, "
        f"turn3_refused={turns[2]['grounded_refusal']}, chains={res['shared_five_chain_count']}, "
        f"mem_recall={res['shared_five_turn_recall']}, agent_tasks={res['shared_agent_task_count']}"
    )


if __name__ == "__main__":
    main()
