# W7D4 - Ollama Local Inference and Model Comparison

## 1. Objective
Build a reusable Ollama HTTP API client (`W7_shared/ollama_client.py`), verify locally available models (`llama3.2:3b`, `qwen2.5:3b`, `nomic-embed-text`), test 5 distinct prompt categories on `llama3.2:3b`, and compare `llama3.2:3b` versus `qwen2.5:3b` **sequentially** on the 6 GB RTX 4050 GPU (`keep_alive=0` eviction between models) separating cold model-swap latency from warm inference latency.

## 2. Verified Execution Results (`evidence/01_ollama_5prompts_and_model_comparison.txt`)
- **Five-Prompt Suite (`llama3.2:3b`):**
  - `P1_CONCEPT_EXPLANATION`: `10139.01 ms` (cold load after prior embedder), `152` words
  - `P2_SUMMARIZATION`: `620.65 ms`, `29` words
  - `P3_STRUCTURED_JSON`: `397.21 ms`, `json_valid=False` (returned Markdown bullets instead of JSON; honestly recorded limitation highlighting prompt sensitivity)
  - `P4_PYTHON_CODE`: `749.18 ms`, `34` words
  - `P5_ABSTENTION_SAFETY`: `112.05 ms`, `4` words (`Insufficient evidence in context.`)

- **Sequential Model Comparison (`llama3.2:3b` vs `qwen2.5:3b`, 3 Identical Prompts):**

| Metric | `llama3.2:3b` | `qwen2.5:3b` | Observation |
| :--- | :--- | :--- | :--- |
| Cold Latency (Q1) | `4597.77 ms` | `4530.39 ms` | Both include RAM-to-VRAM model loading |
| Reported `load_duration` | `1813.68 ms` | `3083.54 ms` | Explicit VRAM load time reported by Ollama |
| Warm Mean Latency (Q2-Q3) | `1319.29 ms` | `594.57 ms` | `qwen2.5:3b` achieved ~2.2x faster warm decode |
| Automated Rubric Score (/5) | `5.0/5` | `5.0/5` | Full key-term + schema compliance on both |
| Strict JSON Valid (`CMP3`) | `True` | `True` | Both obeyed explicit JSON schema prompt |

- **Full Report & Viva Notes:** [`reports/w7d4_ollama_comparison_report.md`](reports/w7d4_ollama_comparison_report.md).

## 3. Run Commands & Tests
```powershell
# From repository root:
..\cynaris-internship-dhanush\.venv\Scripts\python.exe -m pytest -v weekly-activities/W7D4/tests

# Live 5-prompt + sequential comparison against Ollama (from weekly-activities/):
cd weekly-activities
..\..\cynaris-internship-dhanush\.venv\Scripts\python.exe -m W7D4.src.main
```

- **Test Result (`evidence/02_w7d4_pytest.txt`):** `1 passed` (`0` warnings in W7D4 code; mocked `OllamaAPIClient` + sequential eviction assertions).
- **Artifacts:** [`src/ollama_benchmark.py`](src/ollama_benchmark.py), [`data/processed/w7d4_ollama_comparison.json`](data/processed/w7d4_ollama_comparison.json), [`reports/w7d4_ollama_comparison_report.md`](reports/w7d4_ollama_comparison_report.md).


---

## Offline Technical Review Reference

- **Reviewer:** `Offline AI-Assisted Code Reviewer` (*CIA Review — Offline Reference*; not an external CIA/Grok portal response).
- **Artifacts:** [`evidence/CIA_review_W7D4.html`](evidence/CIA_review_W7D4.html) and [`evidence/CIA_review_W7D4.png`](evidence/CIA_review_W7D4.png).
- **Verified Automated Suite:** `1 passed` (`W7 10/10` total across Week 7).
- **Pending Manual Evidence:** VS Code terminal screenshot (`evidence/W7D4_VSCode_Terminal_Execution.png`) and external CIA mentor interactions (`evidence/W7D4_CIA_review_requests.md`).
