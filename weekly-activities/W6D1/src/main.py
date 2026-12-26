"""W6D1 Main execution: 5-input LCEL chain, 5-turn ConversationBufferMemory, and 2-tool Agent."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from W6D1.src.agent_runner import build_two_tool_agent, run_agent_tasks
from W6D1.src.chains import run_five_chain_inputs
from W6D1.src.llm_config import build_chat_ollama, is_ollama_online
from W6D1.src.memory import ConversationBufferMemory, ConversationalMemoryChain
from W6D1.src.tools import TOOL_EXECUTION_LOG, clear_tool_log

FIVE_MEMORY_TURNS: List[str] = [
    "Hi, I am Dhanush and my Week 6 local RAG project uses ChromaDB on an RTX 4050 GPU.",
    "Remember that my target chunk size is 450 characters with 75 characters overlap.",
    "What GPU hardware and project name did I mention in my first message?",
    "If I keep my stated chunk size and overlap, what percentage of the chunk size is the overlap?",
    "Summarize in one sentence the user name, GPU hardware, and chunk settings from our session.",
]


def run_w6d1(base_dir: Path | None = None, model: str | None = None) -> Dict[str, Any]:
    """Execute complete W6D1 LCEL chains, 5-turn buffer memory, and 2-tool LangChain agent."""
    root = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parents[1]
    data_proc = root / "data" / "processed"
    reports_dir = root / "reports"
    evidence_dir = root / "evidence"
    for d in (data_proc, reports_dir, evidence_dir):
        d.mkdir(parents=True, exist_ok=True)

    if not is_ollama_online():
        raise RuntimeError("Local Ollama daemon is unreachable at configured base_url.")

    llm = build_chat_ollama(model=model, temperature=0.1, num_predict=240)

    # 1. PromptTemplate -> ChatOllama -> StrOutputParser (5 inputs)
    chain_results = run_five_chain_inputs(llm)

    # 2. ConversationBufferMemory across 5 turns
    mem = ConversationBufferMemory(memory_key="history", return_messages=True)
    conv_runner = ConversationalMemoryChain(llm=llm, memory=mem)
    memory_turns = [conv_runner.ask(turn, session_id="w6d1_demo") for turn in FIVE_MEMORY_TURNS]

    # 3. LangChain 1.7 two-tool agent across 3 tasks
    clear_tool_log()
    agent = build_two_tool_agent(llm=llm)
    agent_results = run_agent_tasks(agent)
    tool_logs = list(TOOL_EXECUTION_LOG)

    payload = {
        "model": llm.model,
        "chain_results": chain_results,
        "memory_turns": memory_turns,
        "agent_results": agent_results,
        "tool_logs": tool_logs,
    }
    (data_proc / "w6d1_execution.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Weekly execution report & evidence artifacts
    (reports_dir / "w6d1_execution_report.md").write_text(
        "\n".join(
            [
                "# W6D1 Execution Report - LangChain Fundamentals",
                "",
                f"- **Model:** `{llm.model}` via `langchain-ollama` (`ChatOllama`)",
                f"- **LCEL Chain Inputs Tested:** `{len(chain_results)}`",
                f"- **ConversationBufferMemory Turns Verified:** `{len(memory_turns)}` (`{mem.turn_count('w6d1_demo')}` stored turns)",
                f"- **Two-Tool Agent Tasks Executed:** `{len(agent_results)}` (`calculator`, `web_search_stub`)",
                "",
                "## Agent Tool Usage Summary",
                "",
                "| Task ID | Tools Invoked | Latency (ms) |",
                "|---|---|---:|",
                *[f"| `{a['id']}` | `{', '.join(a['tools_called']) or 'direct'}` | {a['latency_ms']} |" for a in agent_results],
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    (evidence_dir / "01_chain_outputs.txt").write_text(
        "W6D1 LCEL CHAIN (PromptTemplate -> ChatOllama -> StrOutputParser)\n"
        + "=" * 64
        + "\n\n"
        + "\n\n".join(
            f"[{r['id']}] topic='{r['topic']}' latency={r['latency_ms']}ms\nQ: {r['question']}\nA: {r['output']}"
            for r in chain_results
        )
        + "\n",
        encoding="utf-8",
    )
    (evidence_dir / "02_memory_five_turns.txt").write_text(
        "W6D1 CONVERSATION BUFFER MEMORY (5 TURNS)\n"
        + "=" * 64
        + "\n\n"
        + "\n\n".join(
            f"[Turn {t['turn']} | msgs={t['total_messages_in_buffer']} | {t['latency_ms']}ms]\nHuman: {t['input']}\nAI: {t['output']}"
            for t in memory_turns
        )
        + "\n",
        encoding="utf-8",
    )
    (evidence_dir / "03_agent_tool_execution.txt").write_text(
        "W6D1 TWO-TOOL AGENT EXECUTION & LOGS\n"
        + "=" * 64
        + "\n\n"
        + "\n\n".join(
            f"[{a['id']}] tools={a['tools_called']} latency={a['latency_ms']}ms\nTask: {a['task']}\nTrace: {json.dumps(a['trace_steps'])}\nFinal: {a['final_answer']}"
            for a in agent_results
        )
        + f"\n\nRaw Tool Invocation Log:\n{json.dumps(tool_logs, indent=2)}\n",
        encoding="utf-8",
    )
    return payload


def main() -> None:
    res = run_w6d1()
    print(
        f"W6D1 Completed cleanly -> model={res['model']}, chains={len(res['chain_results'])}, "
        f"memory_turns={len(res['memory_turns'])}, agent_tasks={len(res['agent_results'])}, "
        f"tool_calls={len(res['tool_logs'])}"
    )


if __name__ == "__main__":
    main()
