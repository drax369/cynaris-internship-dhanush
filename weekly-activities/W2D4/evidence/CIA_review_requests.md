# W2D4 — Prepared CIA Full Stack Mentor Mode Review Requests (Pending User Submission)

> **Status:** Prepared for genuine user submission in the Cynaris CIA portal.  
> Once you complete each live interaction, save the verbatim CIA responses as:
> - `evidence/W2D4_CIA_review_interaction_1.md`
> - `evidence/W2D4_CIA_review_interaction_2.md`

---

## Prompt for Interaction 1 (Implementation Review)

> Please perform a critical Full Stack Mentor Mode code review of my **W2D4 — Normalisation, Scaling & Cross-Validation** deliverable on branch `feat/aiml-W2-dhanush` (`weekly-activities/W2D4/`):
> - Addresses both the lesson topic (Train/Test Split + Leakage-Safe 5-Fold `Pipeline` CV) and deliverables (`models/scaler.pkl`, `models/preprocessing_pipeline.pkl`, `docs/scaling_comparison.png`, `notebooks/scaling.ipynb`).
> - Excludes `final_score` (never scaled) and `grade` from predictors, splits `64/16` prior to fitting `StandardScaler`, `MinMaxScaler`, and `RobustScaler`, quantifies full-dataset leakage drift, and evaluates `Ridge(alpha=1.0)` cleanly.
> - Tested with `pytest -v` (`4/4` passed), `src.data_validation` (`8/8` passed), and executed `scaling.ipynb` (`0` errors).
> Please inspect for cross-validation leakage safety, `.pkl` schema contract clarity, honest metric interpretation, and test coverage.

## Prompt for Interaction 2 (Final Sign-Off After Any Edits)

> I have addressed any findings from Interaction 1 and re-executed `python -m src.main`, `python -m src.data_validation --execute-notebook`, and `python -m pytest -v` inside `weekly-activities/W2D4/`. Please perform a final pre-commit verification and return your readiness verdict.
