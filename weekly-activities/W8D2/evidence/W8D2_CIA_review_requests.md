# W8D2 — Staged External CIA Full Stack Mentor Mode Prompts

> Use these prompts in the external Cynaris CIA portal for Interactions 1 and 2, saving actual portal responses alongside this folder.

---

## Interaction 1 — Architecture, Disjoint Split Hygiene & Baseline Preservation Review

Please review my Cynaris W8D2 implementation (`weekly-activities/W8D2/`) for **RAG Evaluation with Ragas 0.4.4** (`LangChain 1.7.1`, `ChromaDB 1.5.9`, local Ollama `nomic-embed-text`, `llama3.2:3b` generator, and `qwen2.5:3b` judge).

Specifically audit:
1. Whether [`src/corpus_builder.py`](../src/corpus_builder.py) and [`src/optimizer.py`](../src/optimizer.py) genuinely enforce disjoint split hygiene between `dev_calibration_qa.json` (`5` calibration queries) and `ragas_eval_10qa.json` (`10` held-out evaluation queries).
2. Whether [`src/ragas_evaluator.py`](../src/ragas_evaluator.py) handles Ragas `0.4.4` local Ollama structured-output stability (`format="json"`, `RunConfig(max_workers=1)`) and NaN / parser error tracking (`OutputParserException` on `StringIO`) honestly without metric substitution.
3. Whether `src/main.py` keeps Baseline (`chunk_size=1400, top_k=5`) immutable prior to optimization.

---

## Interaction 2 — Baseline vs Optimized Trade-off & Reporting Critique

In W8D2 live execution on the exact 10 held-out questions:
- Baseline (`chunk_size=1400, top_k=5`): `faithfulness=0.4583`, `answer_relevancy=0.6232` (`1` NaN), `context_precision=0.9233`, `context_recall=0.9300`, deterministic `Doc Precision@k=0.2600`.
- Dev-selected config (`cand_compact_450_k2`, `chunk_size=450, top_k=2`): `context_recall=0.9500` (`+0.0200`), deterministic `Doc Precision@k=0.7500` (`+0.4900`), `MRR=1.0000` (`+0.1300`), QA runtime `-45%`, while mean `faithfulness=0.4000` (`-0.0583`) and `answer_relevancy=0.3721` (`-0.2511`) dropped because `597.9`-char `k=2` chunks triggered conservative 3B abstentions on multi-clause queries (`EVAL04`, `EVAL05`).

Please critique our root-cause explanation in [`reports/w8d2_ragas_evaluation_report.md`](../reports/w8d2_ragas_evaluation_report.md), our dev objective weighting flaw (`55%` doc Precision@k with no minimum span guard), and confirm `tests/test_w8d2.py` (`5/5` passed) provides strong offline CI guardrails.
