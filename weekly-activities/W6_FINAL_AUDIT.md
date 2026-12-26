# Cynaris AI/ML Internship - Week 6 Final Audit Report (`W6D1`-`W6D5`)

**Audit Date:** `2026-12-26`
**Repository:** `C:\Users\Dhanush\CYNARIS_INTERNSHIP\cynaris-internship-main`
**Active Branch:** `feat/aiml-W6-dhanush` *(latest verified commit `c08dd58`; local and `origin/feat/aiml-W6-dhanush` synchronized)*
**Python Environment:** `.venv` (`Python 3.11.9`, `langchain==1.7.1`, `langchain-core==1.9.6`, `langchain-ollama==1.2.0`, `langchain-chroma==1.2.0`, `chromadb==1.5.9`, `streamlit==1.69.0`)

---

## 1. Day-by-Day Verification Matrix

| Day | Key Outcomes Verified Live (`llama3.2:3b` + `nomic-embed-text`) | Unit / Integration Pytest | Manual Evidence Status |
|---|---|---:|---|
| **W6D1** | `5` LCEL chain runs (`844-4713 ms`), `5` memory turns (`10` msgs), `3` agent tasks (`calculator`, `web_search_stub`, both) | `4 passed` (`0` warnings) | Screenshot & 2 CIA reviews Pending |
| **W6D2** | `5`-turn follow-up recall `1.000`, `cross_session_leak=False`, shared `5` chains + `3` agents | `1 passed` (`0` warnings) | Screenshot & 2 CIA reviews Pending |
| **W6D3** | `3` ReAct tasks (`calculator`, `web_search_stub`, hybrid), `4` error-recovery probes, shared `5` chains + `5`-turn recall `1.0` | `2 passed` (`0` warnings) | Screenshot & 2 CIA reviews Pending |
| **W6D4** | `25` cosine chunks (`20` sample docs + `5` PDF chunks, `768-D`), metadata filter (`category='memory'`), top-3 PDF RAG verified honestly | `1 passed` (`0` warnings) | Screenshot & 2 CIA reviews Pending |
| **W6D5** | Multi-PDF dedup (`5` added / `5` skipped), follow-up *"that guide"* retrieval (`0.7100`), Tokyo refusal (`True`), polished Streamlit `AppTest` | `2 passed` (`0` warnings) | Screenshots & 2 CIA reviews Pending |

---

## 2. Full Week 6 & Week 5 Cross-Check Summary

- **Combined Week 6 Suite (`W6D1`-`W6D5`):** `10 passed in 10.54s` (`0` failures, `0` skipped, `0` warnings) verified in [`W6D5/evidence/03_final_week6_pytest.txt`](W6D5/evidence/03_final_week6_pytest.txt).
- **Per-Day Standalone Isolation:** Tested per day independently (`W6D1`: `4`, `W6D2`: `1`, `W6D3`: `2`, `W6D4`: `1`, `W6D5`: `2`) with zero import collisions.
- **Week 5 Preservation:** `langchain==1.7.1` introduced zero package downgrades and Week 1-5 files were never modified.

---

## 3. Known Limitations & Pending Manual Evidence

1. **Simulated Web Search:** `web_search_stub` returns static local reference snippets labelled `[SIMULATED WEB STUB]`, never live internet calls.
2. **Top-K Chunk Boundary (W6D4 Observed Behavior):** In W6D4, `top_k=3` retrieved chunks `p2_c1`, `p2_c2`, and `p1_c1` (leaving similarity floor `0.35` in rank #4 `p3_c2`); `llama3.2:3b` accurately refused extrapolating `0.35`, confirming grounded non-hallucination.
3. **Follow-Up Query Clarification Note (W6D5):** When an out-of-scope Turn 3 query matches zero chunks, `DocumentChatbotService` runs a condensed clarification check against the previous user topic before confirming grounded refusal (`Insufficient information in the supplied documents.`).
4. **Pending CIA Interactions (10 Total, 2/Day):** Structured requests stored in `W6D{1..5}/evidence/W6D{1..5}_CIA_review_requests.md`. Genuine portal submissions pending.
5. **Pending Genuine Screenshots (6 Total):** `5` VS Code terminal screenshots (`W6D1`-`W6D5`) and `1` live Streamlit UI screenshot (`W6D5`) remain **Pending**.
6. **Git Publication Status:** `W6D1`-`W6D5` are committed and pushed to `origin/feat/aiml-W6-dhanush` with two commits per day (`documentation/evidence` and `implementation/tests/data`), latest verified commit `c08dd58`, and remote synchronization verified. Only the two master documents (`weekly-activities/W6_README.md` and `weekly-activities/W6_FINAL_AUDIT.md`) remain untracked at this stage, alongside pre-existing unrelated W5 artifacts and generated ChromaDB runtime stores (`W6D4/data/chroma_store/` and `W6D5/data/chroma_store/`), which are intentionally excluded from publication and regenerated via `python -m W6D4.src.main` / `python -m W6D5.src.main`.
