# W5D1 — Ollama Local LLM Comparison Report (Llama 3.2 3B vs Qwen 2.5 3B)

## Model Metadata & VRAM Profile

| Model Tag | Family | Params | Quantization | Context | Disk Size (GB) |
|---|---|---|---|---:|---:|
| `llama3.2:3b` | llama | 3.2B | Q4_K_M | 131072 | 1.88 |
| `qwen2.5:3b` | qwen2 | 3.1B | Q4_K_M | 32768 | 1.8 |
| `nomic-embed-text:latest` | nomic-bert | 137M | F16 | 2048 | 0.26 |

## Three-Question Side-by-Side Comparison Averages

| Model | Avg Latency (ms) | Avg Tokens/s | Avg Keyword Coverage | Avg Words |
|---|---:|---:|---:|---:|
| `llama3.2:3b` | 1957.52 | 82.28 | 0.42 | 104.33 |
| `qwen2.5:3b` | 10542.75 | 84.34 | 0.42 | 110.67 |

## Evidence-Based Observations
- **Hardware Fit:** Both `llama3.2:3b` (`~2.0 GB`) and `qwen2.5:3b` (`~1.8 GB`, loaded sequentially) run comfortably within the RTX 4050 `6,141 MiB` VRAM envelope alongside `nomic-embed-text` (`~0.27 GB`).
- **Measured Trade-Offs:** Exact per-question latency, tokens/sec, JSON schema adherence, and technical completeness depend on task structure (see `data/processed/w5d1_model_comparison.csv`). No blanket winner is declared beyond the measured rubric.
