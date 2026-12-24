# W2D5 — Self-Review Checklist

## Implementation & Architecture
- [x] Raw Titanic CSV copied to `data/raw/titanic.csv` (`891 × 15`) without modifying `W1D4`.
- [x] `preprocessing/pipeline.py` exposes `preprocess(df)` with a concise three-line docstring.
- [x] Target `survived` resolved explicitly by column name rather than assuming last-column position.
- [x] Direct proxy `alive` and redundant columns (`class`, `who`, `adult_male`, `embark_town`, `alone`) excluded from predictors.
- [x] Leak-free engineered features implemented (`family_size`, `is_alone`, `has_deck`, `fare_per_person`) with zero-denominator guard.
- [x] Stratified train/test split (`712 / 179`) performed strictly before fitting imputers, encoders, and `StandardScaler`.
- [x] Unseen categories supported via `OneHotEncoder(handle_unknown="ignore")`.
- [x] Fitted pipeline serialized cleanly to `models/titanic_preprocessing_pipeline.pkl`.

## Execution, Validation & Tests
- [x] `python preprocessing/pipeline.py` executed cleanly (`exit=0`, 0 missing values in train/test CSVs).
- [x] `python -m src.data_validation` passed `8/8` checks (`titanic_missingness_profile.png`, `titanic_engineered_features.png`, `titanic_numeric_scaling_comparison.png` verified via Pillow).
- [x] `python -m pytest -v` passed `11/11` tests (`2` non-blocking upstream Matplotlib/Seaborn deprecation warnings documented in `README.md`), including `tmp_path` isolation.
- [x] `notebooks/titanic_preprocessing_pipeline.ipynb` executed end-to-end (`9` cells, `4` code cells, sequential counts `[1, 2, 3, 4]`, `0` errors).
- [x] Evidence logs captured under `evidence/01_pipeline_execution.txt`, `02_validation_results.txt`, and `03_pytest_results.txt` in UTF-8 with BOM.

## Pending Manual Portal, Screenshot & Git Steps
- [ ] Manual VS Code terminal execution screenshots captured by intern.
- [ ] Genuine CIA Interaction 1 & Interaction 2 code reviews submitted via `evidence/CIA_review_requests.md`.
- [ ] Changes staged, committed, and pushed individually after explicit approval.
