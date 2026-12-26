"""Token counting (tiktoken o200k_base), verified commercial pricing matrix, INR conversion, and XLSX audit."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List

import openpyxl
from openpyxl.styles import Font, PatternFill
import pandas as pd
import tiktoken

ENCODING_NAME = "o200k_base"
PRICING_ACCESSED_DATE = "2026-12-26"
USD_TO_INR_RATE = 92.8311
INR_RATE_SOURCE = (
    "Financial Benchmarks India Pvt. Ltd. (FBIL) / RBI Reference Rate published 2026-12-24 "
    "(accessed 2026-12-26 via MSEI / FBIL benchmark series): 1 USD = 92.8311 INR."
)


@dataclass(frozen=True)
class ModelPricingSpec:
    """Verified per-1M token pricing specification with provenance."""

    model: str
    provider: str
    input_per_1m_usd: float
    output_per_1m_usd: float
    source_url: str
    accessed_date: str
    notes: str


COMMERCIAL_PRICING: Dict[str, ModelPricingSpec] = {
    "GPT-4o": ModelPricingSpec(
        model="GPT-4o",
        provider="OpenAI",
        input_per_1m_usd=2.50,
        output_per_1m_usd=10.00,
        source_url="https://openai.com/api/pricing/",
        accessed_date=PRICING_ACCESSED_DATE,
        notes="Standard text token tier (verified 2026-12-26); hypothetical API-equivalent comparison.",
    ),
    "GPT-4o mini": ModelPricingSpec(
        model="GPT-4o mini",
        provider="OpenAI",
        input_per_1m_usd=0.15,
        output_per_1m_usd=0.60,
        source_url="https://openai.com/api/pricing/",
        accessed_date=PRICING_ACCESSED_DATE,
        notes="Standard text token tier (verified 2026-12-26); hypothetical API-equivalent comparison.",
    ),
    "Claude Sonnet 4": ModelPricingSpec(
        model="Claude Sonnet 4",
        provider="Anthropic",
        input_per_1m_usd=3.00,
        output_per_1m_usd=15.00,
        source_url="https://www.anthropic.com/pricing",
        accessed_date=PRICING_ACCESSED_DATE,
        notes="Standard API tier without prompt caching (verified 2026-12-26).",
    ),
    "Gemini 2.0 Flash": ModelPricingSpec(
        model="Gemini 2.0 Flash",
        provider="Google AI Studio",
        input_per_1m_usd=0.10,
        output_per_1m_usd=0.40,
        source_url="https://ai.google.dev/gemini-api/docs/pricing",
        accessed_date=PRICING_ACCESSED_DATE,
        notes="Paid standard text/prompt tier (verified 2026-12-26; multimodal/audio billed separately).",
    ),
}


def count_tokens_o200k(text: str) -> int:
    """Count exact tokens using tiktoken GPT-4o o200k_base tokenizer."""
    enc = tiktoken.get_encoding(ENCODING_NAME)
    return len(enc.encode(str(text)))


def calculate_token_cost_usd(
    input_tokens: int,
    output_tokens: int,
    input_price_per_1m: float,
    output_price_per_1m: float,
) -> Dict[str, float]:
    """Compute exact estimated input, output, and total USD spend plus INR conversion."""
    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("Token counts must be non-negative.")
    in_cost = (input_tokens * input_price_per_1m) / 1_000_000.0
    out_cost = (output_tokens * output_price_per_1m) / 1_000_000.0
    total_usd = in_cost + out_cost
    return {
        "estimated_input_cost_usd": round(in_cost, 8),
        "estimated_output_cost_usd": round(out_cost, 8),
        "total_cost_usd": round(total_usd, 8),
        "total_cost_inr": round(total_usd * USD_TO_INR_RATE, 6),
    }


def evaluate_five_week5_prompts(prompts: List[Dict[str, Any]]) -> pd.DataFrame:
    """Measure tiktoken o200k_base counts and hypothetical API-equivalent costs across 5 prompts & 4 models."""
    rows: List[Dict[str, Any]] = []
    for item in prompts:
        prompt_text = str(item["prompt_text"])
        in_tok = count_tokens_o200k(prompt_text)
        out_tok = int(item.get("output_tokens", 120))
        local_ollama_in = int(item.get("ollama_prompt_tokens", in_tok))
        local_ollama_out = int(item.get("ollama_completion_tokens", out_tok))
        for model_name, spec in COMMERCIAL_PRICING.items():
            costs = calculate_token_cost_usd(
                input_tokens=in_tok,
                output_tokens=out_tok,
                input_price_per_1m=spec.input_per_1m_usd,
                output_price_per_1m=spec.output_per_1m_usd,
            )
            rows.append(
                {
                    "prompt_id": item["prompt_id"],
                    "prompt_label": item["label"],
                    "prompt_chars": len(prompt_text),
                    "tiktoken_input_tokens": in_tok,
                    "measured_output_tokens": out_tok,
                    "local_ollama_actual_billed_usd": 0.0,
                    "local_ollama_tokens": local_ollama_in + local_ollama_out,
                    "commercial_model_equivalent": model_name,
                    "estimated_input_cost_usd": costs["estimated_input_cost_usd"],
                    "estimated_output_cost_usd": costs["estimated_output_cost_usd"],
                    "total_cost_usd": costs["total_cost_usd"],
                    "total_cost_inr": costs["total_cost_inr"],
                }
            )
    return pd.DataFrame(rows)


def generate_token_cost_audit_xlsx(
    output_xlsx: Path,
    prompt_cost_df: pd.DataFrame,
    usage_log_df: pd.DataFrame,
    optimization_summary_df: pd.DataFrame,
) -> Path:
    """Create formatted multi-sheet Excel audit workbook at reports/token_cost_audit.xlsx."""
    target = Path(output_xlsx)
    target.parent.mkdir(parents=True, exist_ok=True)

    pricing_rows = [asdict(v) for v in COMMERCIAL_PRICING.values()]
    pricing_df = pd.DataFrame(pricing_rows)
    pricing_df["usd_to_inr_benchmark"] = USD_TO_INR_RATE
    pricing_df["inr_benchmark_source"] = INR_RATE_SOURCE

    with pd.ExcelWriter(target, engine="openpyxl") as writer:
        prompt_cost_df.to_excel(writer, sheet_name="Prompt_Cost_Matrix", index=False)
        pricing_df.to_excel(writer, sheet_name="Verified_Pricing_Sources", index=False)
        usage_log_df.to_excel(writer, sheet_name="Request_Usage_Log", index=False)
        optimization_summary_df.to_excel(writer, sheet_name="Optimisation_Summary", index=False)

    wb = openpyxl.load_workbook(target)
    header_fill = PatternFill(start_color="1E3A8A", end_color="1E3A8A", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True)
    for ws in wb.worksheets:
        ws.freeze_panes = "A2"
        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font
        for col in ws.columns:
            max_len = max((len(str(c.value or "")) for c in col), default=10)
            ws.column_dimensions[col[0].column_letter].width = min(max_len + 4, 48)
    wb.save(target)
    return target
