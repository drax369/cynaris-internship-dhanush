"""W6D3 Main execution: Tools, ReAct agent traces, error recovery, plus 5-chain/5-turn check."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from W6D1.src.chains import run_five_chain_inputs
from W6D1.src.llm_config import build_chat_ollama, is_ollama_online
from W6D2.src.conversation_manager import MultiSessionMemoryEvaluator
from W6D3.src.react_agent import run_w6d3_react_suite


def run_w6d3(base_dir: Path | None = None, model: str | None = None) -> Dict[str, Any]:
    """Execute W6D3 ReAct agent tasks, error recovery, and shared 5-chain/5-turn checks."""
    root = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parents[1]
    data_proc = root / "data" / "processed"
    reports_dir = root / "reports"
    evidence_dir = root / "evidence"
    for d in (data_proc, reports_dir, evidence_dir):
        d.mkdir(parents=True, exist_ok=True)

    if not is_ollama_online():
        raise RuntimeError("Local Ollama daemon unreachable at configured base_url.")

    llm = build_chat_ollama(model=model, temperature=0.1, num_predict=240)
    react_res = run_w6d3_react_suite(llm)

    # Repeated lesson coverage via shared reusable modules (zero code duplication)
    chains = run_five_chain_inputs(llm)
    mem_eval = MultiSessionMemoryEvaluator(llm).run_five_turn_retention_check(session_id="w6d3_mem")

    payload = {
        "model": llm.model,
        **react_res,
        "five_chain_count": len(chains),
        "five_turn_recall": mem_eval["mean_followup_recall"],
    }
    (data_proc / "w6d3_execution.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    (reports_dir / "w6d3_agent_report.md").write_text(
        "\n".join(
            [
                "# W6D3 Report - LangChain Tools & ReAct Agents",
                "",
                f"- **Model:** `{llm.model}` | **Tools:** `calculator` (AST-safe), `web_search_stub` (explicit static fixture)",
                f"- **Tool Error Probes Verified:** `{len(react_res['error_probes'])}`",
                f"- **ReAct Agent Tasks Completed:** `{len(react_res['agent_tasks'])}`",
                f"- **Shared Day Verification:** `{len(chains)}` chain inputs + `{mem_eval['turn_count']}`-turn memory (`recall={mem_eval['mean_followup_recall']}`).",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    (evidence_dir / "01_react_agent_traces.txt").write_text(
        "W6D3 REACT TOOL-CALLING AGENT TRACES (3 TASKS)\n"
        + "=" * 64
        + "\n\n"
        + "\n\n".join(
            f"[{t['id']}] tools={t['tools_called']} latency={t['latency_ms']}ms\nTask: {t['task']}\n{t['react_formatted']}"
            for t in react_res["agent_tasks"]
        )
        + "\n",
        encoding="utf-8",
    )
    (evidence_dir / "02_tool_error_handling_and_logs.txt").write_text(
        "W6D3 TOOL VALIDATION PROBES & INVOCATION LOG\n"
        + "=" * 64
        + f"\nError Probes:\n{json.dumps(react_res['error_probes'], indent=2)}\n"
        + f"\nLive Agent Tool Log:\n{json.dumps(react_res['tool_log'], indent=2)}\n",
        encoding="utf-8",
    )
    return payload


def main() -> None:
    res = run_w6d3()
    print(
        f"W6D3 Completed -> agent_tasks={len(res['agent_tasks'])}, "
        f"error_probes={len(res['error_probes'])}, chains={res['five_chain_count']}, recall={res['five_turn_recall']}"
    )


if __name__ == "__main__":
    main()
