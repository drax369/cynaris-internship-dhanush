# W2D5 — CIA Technical Review Request Prompts

> Use these ready-to-submit prompts in the Cynaris Intelligent Assistant (CIA) portal after capturing genuine VS Code terminal screenshots. Do not fabricate responses offline.

## Interaction 1 — Initial Technical Code Review Prompt

```text
Please conduct an in-depth technical code review of my Week 2 Day 5 (W2D5) activity: End-to-End Titanic Preprocessing Pipeline.

Project location: weekly-activities/W2D5/
Branch: feat/aiml-W2-dhanush

Summary of implementation:
- Exposed `preprocess(df)` with a concise three-line docstring in `preprocessing/pipeline.py`.
- Separated `survived` explicitly by column name (not last-column assumption) and excluded target-proxy `alive` alongside redundant columns (`class`, `who`, `adult_male`, `embark_town`, `alone`).
- Engineered `family_size`, `is_alone`, `has_deck`, and zero-denominator-safe `fare_per_person`.
- Split data 80/20 stratified (`712` train / `179` test) BEFORE fitting `ColumnTransformer` (`SimpleImputer`, `OneHotEncoder(handle_unknown="ignore")`, `StandardScaler`).
- Serialized the fitted preprocessor to `models/titanic_preprocessing_pipeline.pkl`.
- Verified with `python preprocessing/pipeline.py` (0 missing values across all 22 processed features, 5-fold CV LogisticRegression accuracy 0.7964 / holdout 0.8156), `python -m src.data_validation` (8/8 checks), `python -m pytest -v` (11/11 passed, 2 non-blocking upstream Seaborn/Matplotlib warnings), and executed notebook `notebooks/titanic_preprocessing_pipeline.ipynb` (9 cells, 4 code cells, 0 errors).

Please critically review architecture, leakage safety, feature engineering decisions, unseen-category handling, serialization safety, test coverage, and documentation quality, and list prioritized actionable findings before committing.
```

## Interaction 2 — Follow-Up Verification Prompt (Use After Addressing Interaction 1 Findings)

```text
Please conduct a follow-up verification review of my updated W2D5 Titanic Preprocessing Pipeline implementation after addressing Interaction 1 findings. Re-check `preprocessing/pipeline.py`, `src/data_validation.py`, `tests/`, and `README.md`, and provide a final commit-readiness verdict.
```
