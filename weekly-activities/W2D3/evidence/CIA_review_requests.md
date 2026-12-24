# W2D3 — Prepared CIA Full Stack Mentor Mode Review Requests (Pending User Submission)

> **Status:** Prepared for genuine user submission in the Cynaris CIA portal.  
> Once you complete each live interaction, save the verbatim CIA responses as:
> - `evidence/W2D3_CIA_review_interaction_1.md`
> - `evidence/W2D3_CIA_review_interaction_2.md`

---

## Prompt for Interaction 1 (Implementation Review)

> Please perform a critical Full Stack Mentor Mode code review of my **W2D3 — Feature Engineering** deliverable on branch `feat/aiml-W2-dhanush` (`weekly-activities/W2D3/`):
> - Documents the lesson-title (`SMOTE`) vs. deliverable (`Feature Engineering`) mismatch cleanly and omits SMOTE on the continuous `final_score` regression target.
> - Engineers 6 input-only features (`has_zero_assignments`, `study_hrs_per_assignment`, `workload_efficiency_index`, `prep_intensity_score`, `midterm_per_study_hr`, `is_collaborative_study`) from W2D2's `cleaned_dataset.csv` (`80 x 7` $\to$ `80 x 13`) without accessing `final_score` or `grade`.
> - Tested with `pytest -v` (`7/7` passed) and `src.data_validation` (`6/6` passed), plus executed `notebooks/feature_engineering.ipynb` (`0` errors).
> Please inspect for collinearity risks (`prep_intensity_score` linear combination), zero-denominator edge cases, test rigor, and documentation quality.

## Prompt for Interaction 2 (Final Sign-Off After Any Edits)

> I have addressed any findings from Interaction 1 and re-executed `python -m src.main`, `python -m src.data_validation --execute-notebook`, and `python -m pytest -v` inside `weekly-activities/W2D3/`. Please perform a final pre-commit verification and return your readiness verdict.
