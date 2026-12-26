"""W6D2 Main execution: 5-turn follow-up retention, session isolation, plus W6D1 chain/agent check."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from W6D1.src.agent_runner import build_two_tool_agent, run_agent_tasks
from W6D1.src.chains import run_five_chain_inputs
from W6D1.src.llm_config import build_chat_ollama, is_ollama_online
from W6D1.src.tools import clear_tool_log
from W6D2.src.conversation_manager import MultiSessionMemoryEvaluator


def run_w6d2(base_dir: Path | None = None, model: str | None = None) -> Dict[str, Any]:
    """Execute W6D2 memory retention, follow-up & isolation checks plus shared chain/agent verification."""
    root = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parents[1]
    data_proc = root / "data" / "processed"
    reports_dir = root / "reports"
    evidence_dir = root / "evidence"
    for d in (data_proc, reports_dir, evidence_dir):
        d.mkdir(parents=True, exist_ok=True)

    if not is_ollama_online():
        raise RuntimeError("Local Ollama daemon unreachable at configured base_url.")

    llm = build_chat_ollama(model=model, temperature=0.1, num_predict=240)
    evaluator = MultiSessionMemoryEvaluator(llm=llm)

    retention = evaluator.run_five_turn_retention_check(session_id="w6d2_main")
    isolation = evaluator.verify_session_isolation(session_a="w6d2_main", session_b="w6d2_isolated")

    # Day-level shared verification of 5 chain inputs and 3 agent tasks reusing W6D1 cleanly
    chain_results = run_five_chain_inputs(llm)
    clear_tool_log()
    agent = build_two_tool_agent(llm=llm)
    agent_results = run_agent_tasks(agent)

    payload = {
        "model": llm.model,
        "retention_five_turns": retention,
        "session_isolation": isolation,
        "chain_results_count": len(chain_results),
        "agent_results_count": len(agent_results),
        "chain_results": chain_results,
        "agent_results": agent_results,
    }
    (data_proc / "w6d2_execution.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    (reports_dir / "w6d2_memory_report.md").write_text(
        "\n".join(
            [
                "# W6D2 Report - LangChain Memory & Conversation History",
                "",
                f"- **Model:** `{llm.model}` | **Turns Buffered:** `{retention['turn_count']}` (`{retention['buffered_messages']}` messages)",
                f"- **Follow-Up Recall Score (Turns 3-5):** `{retention['mean_followup_recall']}`",
                f"- **Cross-Session Memory Leak:** `{isolation['cross_session_leak']}`",
                f"- **Shared Day Verification:** `{len(chain_results)}` chain inputs + `{len(agent_results)}` agent tasks executed via W6D1 helpers.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    (evidence_dir / "01_five_turn_followup_memory.txt").write_text(
        "W6D2 5-TURN CONTEXT-DEPENDENT MEMORY & SESSION ISOLATION\n"
        + "=" * 64
        + f"\nMean Follow-Up Recall: {retention['mean_followup_recall']}\n\n"
        + "\n\n".join(
            f"[Turn {t['turn']} | recall={t['recall_score']} matched={t['matched_recall']}]\nHuman: {t['input']}\nAI: {t['output']}"
            for t in retention["turns"]
        )
        + f"\n\nSession Isolation Check (session_b clean? leak={isolation['cross_session_leak']}):\n{isolation['session_b_response']}\n",
        encoding="utf-8",
    )
    (evidence_dir / "02_chain_and_agent_check.txt").write_text(
        "W6D2 SHARED CHAIN (5 INPUTS) & AGENT (3 TASKS) CHECK\n"
        + "=" * 64
        + f"\nChain inputs executed: {len(chain_results)}\nAgent tasks executed: {len(agent_results)}\n"
        + json.dumps(
            {
                "chains": [{"id": c["id"], "latency_ms": c["latency_ms"]} for c in chain_results],
                "agents": [{"id": a["id"], "tools": a["tools_called"], "latency_ms": a["latency_ms"]} for a in agent_results],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return payload


def main() -> None:
    res = run_w6d2()
    print(
        f"W6D2 Completed -> recall={res['retention_five_turns']['mean_followup_recall']}, "
        f"leak={res['session_isolation']['cross_session_leak']}, "
        f"chains={res['chain_results_count']}, agents={res['agent_results_count']}"
    )


if __name__ == "__main__":
    main()
