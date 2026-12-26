"""Streamlit Cost Optimisation Dashboard reading persisted W5D6 audit telemetry."""

from __future__ import annotations

import json
from pathlib import Path
import sys

_DAY_DIR = Path(__file__).resolve().parents[1]
_WEEKLY_DIR = _DAY_DIR.parent
for _p in (str(_DAY_DIR), str(_WEEKLY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pandas as pd
import streamlit as st


def render_dashboard() -> None:
    """Display collected request telemetry, baseline vs optimised costs, cache hits, and routing rules."""
    st.set_page_config(page_title="Cynaris W5 LLM Cost Optimisation Dashboard", layout="wide")
    st.title("Cynaris W5 — LLM Cost Optimisation & Telemetry Dashboard")
    st.caption(
        "Actual local Ollama execution costs $0.00 in API fees; USD/INR columns show verified commercial API-equivalent projections."
    )

    summary_file = _DAY_DIR / "data" / "processed" / "w5d6_dashboard_summary.json"
    usage_csv = _DAY_DIR / "data" / "processed" / "w5d6_usage_log.csv"
    prompt_csv = _DAY_DIR / "data" / "processed" / "w5d6_prompt_cost_matrix.csv"

    if not summary_file.exists():
        st.error(f"Dashboard data missing at {summary_file}. Run `python -m src.main` inside W5D6 first.")
        return

    data = json.loads(summary_file.read_text(encoding="utf-8"))
    kpis = data["tracker_kpis"]
    opt = data["baseline_vs_optimised"]
    comp = data["compression_experiment"]["compression_stats"]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Tracked Requests", kpis["total_requests"])
    c2.metric("Input / Output Tokens", f"{kpis['total_input_tokens']:,} / {kpis['total_output_tokens']:,}")
    c3.metric("Hypothetical Spend (USD)", f"${kpis['estimated_spend_usd']:.5f}")
    c4.metric("Hypothetical Spend (INR)", f"₹{kpis['estimated_spend_inr']:.4f}")
    c5.metric("Cache Hit Rate", f"{kpis['cache_hit_rate'] * 100:.1f}%")

    st.divider()
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Baseline vs Optimised Equivalent Spend")
        st.dataframe(pd.DataFrame([opt]), width="stretch")
        st.subheader("Prompt Compression Experiment (Fallback rate=0.4)")
        st.json(comp)
    with col_b:
        st.subheader("Model Usage Breakdown & Daily Spend")
        st.bar_chart(pd.Series(kpis["model_usage"], name="Requests"))
        if kpis["daily_spend"]:
            st.dataframe(pd.DataFrame(kpis["daily_spend"]), width="stretch")

    st.divider()
    if usage_csv.exists():
        st.subheader("Request-Level Usage Audit Log")
        st.dataframe(pd.read_csv(usage_csv), width="stretch")
    if prompt_csv.exists():
        st.subheader("Five-Prompt Commercial Equivalence Matrix (o200k_base)")
        st.dataframe(pd.read_csv(prompt_csv), width="stretch")


if __name__ == "__main__":
    render_dashboard()
