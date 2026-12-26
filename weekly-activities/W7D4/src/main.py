"""Executable CLI runner for W7D4 Ollama Local Inference and Model Comparison."""

from __future__ import annotations

import json
from pathlib import Path

from W7_shared.ollama_client import OllamaAPIClient
from W7D4.src.ollama_benchmark import OllamaComparisonSuite


DAY_DIR = Path(__file__).resolve().parents[1]
JSON_PATH = DAY_DIR / "data" / "processed" / "w7d4_ollama_comparison.json"
REPORT_PATH = DAY_DIR / "reports" / "w7d4_ollama_comparison_report.md"
EVIDENCE_PATH = DAY_DIR / "evidence" / "01_ollama_5prompts_and_model_comparison.txt"


def format_w7d4_report(payload: dict) -> str:
    status = payload["model_verification"]
    five = payload["five_prompts"]
    comp = payload["model_comparison"]
    summaries = comp["summaries"]
    m1, m2 = comp["models"]

    lines = [
        "# W7D4 - Ollama Local Inference & Sequential Model Comparison Report",
        "",
        "## 1. Environment & VRAM Safety Protocol",
        f"- **Verified Local Models:** `{status}`",
        "- **GPU Budget:** `NVIDIA GeForce RTX 4050 Laptop GPU` (`6141 MiB` total VRAM).",
        "- **Sequential Execution Rule:** Models are benchmarked strictly one at a time using `keep_alive=0` eviction between models so two 3B Q4_K_M models plus KV cache never compete for VRAM simultaneously.",
        "",
        "## 2. Five-Prompt Diversity Suite (`llama3.2:3b`)",
        "",
        "| Prompt ID | Category | Latency (ms) | Words | Output Tokens | JSON Valid? |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for item in five:
        lines.append(
            f"| `{item['prompt_id']}` | `{item['category']}` | `{item['latency_ms']}` | `{item['word_count']}` | `{item['eval_count']}` | `{item['json_valid']}` |"
        )

    lines.extend(
        [
            "",
            f"## 3. Sequential 3-Question Comparison: `{m1}` vs `{m2}`",
            "",
            "| Metric | " + f"`{m1}` | `{m2}` | Notes |",
            "| :--- | :--- | :--- | :--- |",
            f"| Cold Request Latency (Q1) | `{summaries[m1]['cold_latency_ms']} ms` | `{summaries[m2]['cold_latency_ms']} ms` | Includes weight transfer into GPU VRAM |",
            f"| Cold `load_duration` Reported | `{summaries[m1]['cold_load_duration_ms']} ms` | `{summaries[m2]['cold_load_duration_ms']} ms` | Direct Ollama daemon load telemetry |",
            f"| Warm Mean Latency (Q2-Q3) | `{summaries[m1]['warm_mean_latency_ms']} ms` | `{summaries[m2]['warm_mean_latency_ms']} ms` | Steady-state resident VRAM decode speed |",
            f"| Mean Output Words | `{summaries[m1]['mean_word_count']}` | `{summaries[m2]['mean_word_count']}` | Verbosity comparison |",
            f"| Mean Automated Rubric (/5) | `{summaries[m1]['mean_rubric_5']}` | `{summaries[m2]['mean_rubric_5']}` | Instruction adherence + key terms + completeness |",
            f"| Strict JSON Valid (CMP3) | `{summaries[m1]['json_valid_cmp3']}` | `{summaries[m2]['json_valid_cmp3']}` | Parsed without markdown wrappers |",
            "",
            "### Per-Question Side-by-Side Traces",
            "",
        ]
    )
    for r1, r2 in zip(comp["per_model"][m1], comp["per_model"][m2]):
        lines.append(f"#### {r1['qid']} ({r1['label']}, `{r1['state']}`)")
        lines.append(f"- **`{m1}`** (`{r1['latency_ms']} ms`, load=`{r1['load_duration_ms']} ms`, rubric=`{r1['rubric']['overall_rubric_5']}/5`, words=`{r1['word_count']}`):")
        lines.append(f"  > {' '.join(r1['response'].splitlines())[:420]}")
        lines.append(f"- **`{m2}`** (`{r2['latency_ms']} ms`, load=`{r2['load_duration_ms']} ms`, rubric=`{r2['rubric']['overall_rubric_5']}/5`, words=`{r2['word_count']}`):")
        lines.append(f"  > {' '.join(r2['response'].splitlines())[:420]}")
        lines.append("")

    lines.extend(
        [
            "## 4. Key Trade-Offs & Viva Review Notes",
            "1. **Why Ollama vs Cloud APIs:** Local privacy (no external telemetry/document exfiltration), zero per-token variable billing, deterministic seed reproducibility, and offline resilience — traded against hardware VRAM caps and smaller context/reasoning capacity vs frontier models.",
            "2. **Cold vs Warm Latency Separation:** Measuring first-call latency alongside warm steady-state latency avoids falsely penalizing a model's inference throughput for one-time RAM-to-VRAM weight loading.",
            "3. **How `temperature`, `num_ctx`, and `keep_alive` Control Local Inference:** `temperature=0.0-0.1` minimizes hallucinated syntax in JSON/code outputs; `num_ctx` bounds KV-cache VRAM allocation; `keep_alive=0` forces immediate VRAM release before swapping models.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    client = OllamaAPIClient()
    suite = OllamaComparisonSuite(client=client)
    verification = suite.verify_environment()
    five_prompts = suite.run_five_prompts()
    comparison = suite.compare_models_sequentially()

    payload = {
        "model_verification": verification,
        "five_prompts": five_prompts,
        "model_comparison": comparison,
    }
    JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(format_w7d4_report(payload), encoding="utf-8")

    m1, m2 = comparison["models"]
    s1, s2 = comparison["summaries"][m1], comparison["summaries"][m2]
    ev_lines = [
        "=== W7D4 LIVE OLLAMA INFERENCE & SEQUENTIAL MODEL COMPARISON ===",
        f"Verified Models: {verification}",
        f"5-Prompt Suite ({m1}): " + ", ".join(f"{x['prompt_id']}={x['latency_ms']}ms" for x in five_prompts),
        f"{m1} -> cold={s1['cold_latency_ms']} ms (load={s1['cold_load_duration_ms']} ms) | warm_mean={s1['warm_mean_latency_ms']} ms | rubric={s1['mean_rubric_5']}/5 | json_ok={s1['json_valid_cmp3']}",
        f"{m2} -> cold={s2['cold_latency_ms']} ms (load={s2['cold_load_duration_ms']} ms) | warm_mean={s2['warm_mean_latency_ms']} ms | rubric={s2['mean_rubric_5']}/5 | json_ok={s2['json_valid_cmp3']}",
        "",
    ]
    for item in five_prompts:
        ev_lines.append(f"[{item['prompt_id']}] {item['latency_ms']} ms | words={item['word_count']} | json_valid={item['json_valid']} -> {' '.join(item['response'].splitlines())[:160]}")
    EVIDENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVIDENCE_PATH.write_text("\n".join(ev_lines) + "\n", encoding="utf-8")
    print("\n".join(ev_lines))


if __name__ == "__main__":
    main()
