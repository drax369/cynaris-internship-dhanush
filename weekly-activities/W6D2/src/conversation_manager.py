"""W6D2 Multi-turn session memory extension reusing W6D1 ConversationBufferMemory without duplication."""

from __future__ import annotations

from typing import Any, Dict, List

from langchain_core.runnables import Runnable

from W6D1.src.llm_config import get_logger
from W6D1.src.memory import ConversationBufferMemory, ConversationalMemoryChain

logger = get_logger("w6.d2.memory")

CONTEXT_DEPENDENT_FIVE_TURNS: List[Dict[str, Any]] = [
    {
        "turn": 1,
        "prompt": "My project codename is Project Sentinel, built on ChromaDB with vector dimension 768.",
        "expected_recall": [],
    },
    {
        "turn": 2,
        "prompt": "We deploy it on an RTX 4050 GPU using llama3.2:3b with chunk_size 450.",
        "expected_recall": [],
    },
    {
        "turn": 3,
        "prompt": "What codename and embedding vector dimension did I specify earlier?",
        "expected_recall": ["sentinel", "768"],
    },
    {
        "turn": 4,
        "prompt": "Which GPU and chunk size does it run on?",
        "expected_recall": ["4050", "450"],
    },
    {
        "turn": 5,
        "prompt": "Give a concise two-line recap linking the codename, vector dimension, GPU, and chunk size.",
        "expected_recall": ["sentinel", "768", "4050", "450"],
    },
]


class MultiSessionMemoryEvaluator:
    """Evaluates multi-turn context retention, follow-up pronoun resolution, and session isolation."""

    def __init__(self, llm: Runnable) -> None:
        self.memory = ConversationBufferMemory(memory_key="history", return_messages=True)
        self.runner = ConversationalMemoryChain(
            llm=llm,
            system_prompt=(
                "You are a precise AI memory assistant. Retain all user-provided facts across conversation turns "
                "and resolve pronouns like 'it' or 'that' accurately from earlier turns."
            ),
            memory=self.memory,
        )

    def run_five_turn_retention_check(self, session_id: str = "w6d2_main") -> Dict[str, Any]:
        """Run 5 context-dependent turns and measure recall rate on follow-up probes."""
        turns_log: List[Dict[str, Any]] = []
        for spec in CONTEXT_DEPENDENT_FIVE_TURNS:
            result = self.runner.ask(spec["prompt"], session_id=session_id)
            out_low = result["output"].lower()
            expected = spec["expected_recall"]
            hits = [kw for kw in expected if kw.lower() in out_low]
            recall_score = round(len(hits) / len(expected), 3) if expected else None
            turns_log.append(
                {
                    **result,
                    "expected_recall": expected,
                    "matched_recall": hits,
                    "recall_score": recall_score,
                }
            )

        recall_rows = [t["recall_score"] for t in turns_log if t["recall_score"] is not None]
        mean_recall = round(sum(recall_rows) / len(recall_rows), 3) if recall_rows else 1.0
        history_snapshot = self.memory.load_memory_variables(session_id)["history"]
        logger.info("5-turn follow-up recall score=%.3f (%d messages buffered)", mean_recall, len(history_snapshot))
        return {
            "session_id": session_id,
            "turn_count": self.memory.turn_count(session_id),
            "buffered_messages": len(history_snapshot),
            "mean_followup_recall": mean_recall,
            "turns": turns_log,
        }

    def verify_session_isolation(self, session_a: str = "w6d2_main", session_b: str = "w6d2_isolated") -> Dict[str, Any]:
        """Verify separate session IDs maintain independent memory histories without cross-contamination."""
        res_b = self.runner.ask(
            "What project codename or GPU hardware have we discussed in this session?",
            session_id=session_b,
        )
        leaked = "sentinel" in res_b["output"].lower() or "4050" in res_b["output"].lower()
        return {
            "session_a_turns": self.memory.turn_count(session_a),
            "session_b_turns": self.memory.turn_count(session_b),
            "cross_session_leak": leaked,
            "session_b_response": res_b["output"],
        }
