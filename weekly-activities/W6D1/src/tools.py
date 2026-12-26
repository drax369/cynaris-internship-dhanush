"""Safe LangChain @tool implementations: AST-validated Calculator and explicit simulated Web-Search stub."""

from __future__ import annotations

import ast
import math
import operator
from typing import Any, Callable, Dict, List

from langchain_core.tools import tool

from .llm_config import get_logger

logger = get_logger("w6.tools")

_SAFE_BIN_OPS: Dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_SAFE_UNARY_OPS: Dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS: Dict[str, Callable[[float], float]] = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
}

SIMULATED_WEB_INDEX: Dict[str, str] = {
    "ollama": (
        "[SIMULATED WEB STUB] Ollama runs quantized local LLMs (such as llama3.2:3b Q4_K_M at ~2.0 GB "
        "and qwen2.5:3b Q4_K_M at ~1.9 GB) over local HTTP port 11434."
    ),
    "chromadb": (
        "[SIMULATED WEB STUB] ChromaDB persists HNSW vector indices backed by SQLite metadata; setting "
        "hnsw:space='cosine' enables cosine distance ranking (cosine_similarity = 1 - distance)."
    ),
    "langchain": (
        "[SIMULATED WEB STUB] LangChain 1.x composes chains with LCEL pipes (PromptTemplate | ChatOllama | OutputParser), "
        "manages histories via InMemoryChatMessageHistory, and builds agents with langchain.agents.create_agent."
    ),
    "rtx 4050": (
        "[SIMULATED WEB STUB] An NVIDIA RTX 4050 Laptop GPU provides roughly 6 GB (6,141 MiB) VRAM, fitting one 3B "
        "quantized model and nomic-embed-text comfortably without CPU offloading."
    ),
}

TOOL_EXECUTION_LOG: List[Dict[str, Any]] = []


def clear_tool_log() -> None:
    TOOL_EXECUTION_LOG.clear()


def _eval_ast_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BIN_OPS:
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0.0:
            raise ZeroDivisionError("Division by zero is not permitted.")
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent magnitude > 100 rejected for safety.")
        return _SAFE_BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY_OPS:
        return _SAFE_UNARY_OPS[type(node.op)](_eval_ast_node(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
        if len(node.args) != 1 or node.keywords:
            raise ValueError("Safe math functions accept exactly one positional argument.")
        return float(_SAFE_FUNCS[node.func.id](_eval_ast_node(node.args[0])))
    raise ValueError(f"Unsupported or unsafe expression element: {ast.dump(node)}")


def safe_calculate(expression: str) -> str:
    """Safely evaluate basic arithmetic expressions without eval()."""
    expr = (expression or "").strip()
    if not expr or len(expr) > 120:
        raise ValueError("Calculator expression must be 1-120 characters.")
    parsed = ast.parse(expr, mode="eval")
    value = _eval_ast_node(parsed)
    return str(int(value) if value.is_integer() else round(value, 6))


@tool
def calculator(expression: str) -> str:
    """Evaluate a mathematical arithmetic expression safely (e.g. '450 * 0.15' or 'sqrt(144)')."""
    try:
        result = safe_calculate(expression)
        TOOL_EXECUTION_LOG.append({"tool": "calculator", "input": expression, "output": result, "error": None})
        logger.info("Tool[calculator] %s -> %s", expression, result)
        return result
    except Exception as exc:
        err = f"Calculator error: {exc}"
        TOOL_EXECUTION_LOG.append({"tool": "calculator", "input": expression, "output": None, "error": err})
        return err


@tool
def web_search_stub(query: str) -> str:
    """Simulated offline web search stub returning local documented reference snippets (no live network)."""
    q_clean = (query or "").strip()
    if not q_clean:
        err = "Web-search stub error: query must not be empty."
        TOOL_EXECUTION_LOG.append({"tool": "web_search_stub", "input": query, "output": None, "error": err})
        return err

    low = q_clean.lower()
    matches = [snippet for key, snippet in SIMULATED_WEB_INDEX.items() if key in low]
    if not matches:
        out = (
            "[SIMULATED WEB STUB] No exact static fixture matched query "
            f"'{q_clean}'. Note: This tool does not access the live internet."
        )
    else:
        out = " | ".join(matches)
    TOOL_EXECUTION_LOG.append({"tool": "web_search_stub", "input": q_clean, "output": out, "error": None})
    logger.info("Tool[web_search_stub] '%s' -> %d chars", q_clean, len(out))
    return out


DEFAULT_TOOLS = [calculator, web_search_stub]
