# W2D2 — Prepared CIA Full Stack Mentor Mode Review Requests (Pending User Submission)

> **Status:** Prepared for genuine user submission in the Cynaris CIA portal.  
> Once you complete each live interaction, save the verbatim CIA responses as:
> - `evidence/W2D2_CIA_review_interaction_1.md`
> - `evidence/W2D2_CIA_review_interaction_2.md`

---

## Prompt for Interaction 1 (Implementation Review)

> Please perform a critical Full Stack Mentor Mode code review of my **W2D2 — Missing Data Handling** deliverable on branch `feat/aiml-W2-dhanush` (`weekly-activities/W2D2/`):
> - `src/missing_data.py` (`clean_missing_data(df, drop_threshold=0.40)`): drops columns strictly `> 40%` missing (`optional_notes` at `62.5%`), imputes numeric columns via median (`study_hrs = 4.55`) and categorical columns via mode (`study_mode = 'Group_Study'`) with `'Unknown'` fallback, rejects invalid thresholds/empty DataFrames/all-null numeric columns, preserves caller DataFrame, and flags `grade` derivation from `final_score`.
> - `src/main.py`, `src/data_validation.py`, `src/visualizations.py`, `notebooks/missing_data_handling.ipynb`, and `tests/` (`11/11` pytest passed, `7/7` validation checks passed, `0` notebook errors).
> Please inspect for edge cases, train/test imputation leakage risks if embedded downstream, test completeness, and documentation clarity.

## Prompt for Interaction 2 (Final Sign-Off After Any Edits)

> I have addressed any feedback from Interaction 1 and re-executed `python -m src.main`, `python -m src.data_validation --execute-notebook`, and `python -m pytest -v` inside `weekly-activities/W2D2/`. Please perform a final pre-commit verification and return your readiness verdict.
