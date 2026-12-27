# Week 3 Experiment Plan — Recall-Focused ResNet50 Fine-Tuning

- **Client:** Weave Perfect Apparel
- **Internship Organization:** Cynaris Solutions
- **Scope:** `projects/project-01/` (DAGM 2007 Classes 1–6 Proxy Benchmark)

---

## 1. Experiment Objectives

- Satisfy the Week 3 milestone requirement: *"Fine-tune the model focusing on recall for defective class. Report final accuracy, precision, recall, confusion matrix."*
- Meet or exceed client target metrics on validation and held-out benchmark evaluation while preserving accuracy:
  - **Accuracy:** `>= 92.0%` (`0.92`)
  - **Defective-Class Recall:** `>= 91.0%` (`0.91`)
- Investigate whether continued low-LR fine-tuning with configurable positive-class loss weighting and recall-oriented threshold selection reduces false negatives—specifically targeting the Week 1 `Class5` gap—without breaking or overwriting Week 1 artifacts.

---

## 2. Preserved Week 1 Baseline Metrics (DAGM 2007 Classes 1–6)

From `checkpoints/dagm_1_6/training_history.json` and `checkpoints/dagm_1_6/test_evaluation.json`:

| Split | Samples | Accuracy | Precision | Recall | F1 | F2 | FNR | Confusion Matrix `[[TN, FP], [FN, TP]]` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Week 1 Validation (`val.csv`)** | 690 (`601 / 89`) | 0.9957 | 1.0000 | 0.9663 | 0.9829 | 0.9729 | 0.0337 | `[[601, 0], [3, 86]]` |
| **Week 1 Held-Out Test (`test.csv`)** | 3,450 (`2,996 / 454`) | 0.9959 | 0.9955 | 0.9736 | 0.9844 | 0.9779 | 0.0264 | `[[2994, 2], [12, 442]]` |

- **Key Week 1 Gap (`Class5`):** All `3` validation false negatives occurred in `Class5` (`11/14`, `78.57%` recall), and `6` of the `12` held-out test false negatives occurred in `Class5` (`74/80`, `92.50%` recall).

---

## 3. Fine-Tuning Strategy & Checkpoint Initialization

Implemented in `src/training/finetune.py` and `src/models/resnet50.py` (`load_checkpoint_into_classifier`):

- **Strict Full-Checkpoint Restoration:**
  1. Construct the binary `ResNet50` classifier (`Dropout(0.3) -> Linear(2048, 1)`) with `pretrained=False`.
  2. Load `checkpoints/dagm_1_6/best_resnet50.pt` via `torch.load`, extract `model_state_dict`, and verify `fc.1.weight` `(1, 2048)` and `fc.1.bias` `(1,)` exist.
  3. Load with `strict=True`, confirm head tensors match the checkpoint exactly, and record source checkpoint path and SHA-256 (`8E6C688C4A4636ED20A44B8D0FE091DBD5BDCB8EDDB2D31138C7CDD1A924C9A7`).
- **Trainable Layers & Learning Rates:**
  - Unfreeze `layer3`, `layer4`, and `fc`; keep `conv1`, `bn1`, `layer1`, `layer2` frozen with frozen BatchNorm layers in `eval()` mode (`set_stage_eval_modes`).
  - Lower learning rates than Week 1: `backbone_lr = 2e-5` (vs. `1e-4`), `head_lr = 1e-4` (vs. `5e-4`), `AdamW(weight_decay=1e-4)`, `CosineAnnealingLR`, `epochs = 12`, `patience = 5`.
- **Preprocessing & Compute:** `224 x 224`, `batch_size = 16`, `grad_accum_steps = 2`, CUDA AMP FP16, `seed = 42`, existing `DefectTransform` (`is_train=True` on `train.csv` only; deterministic `is_train=False` on `val.csv` and `test.csv`).

---

## 4. Positive-Class Weighting Experiments

- Base positive-class weight from `data/processed/dagm_1_6/train.csv`: `base_pos_weight = 2403 / 357 ≈ 6.7311`.
- Configurable multiplier `--pos-weight-multiplier` (`effective_pos_weight = base_pos_weight * multiplier`), logged alongside exact weights in `week3_experiment_config.json` and `week3_training_history.json`.
- Planned comparison via `--compare-multipliers`:
  - **Baseline weighting (`1.0x`):** `effective_pos_weight ≈ 6.7311`
  - **Moderately increased weighting (e.g., `1.5x` or `2.0x`):** `effective_pos_weight ≈ 10.0966` / `13.4622`
- Candidate runs are saved separately under `checkpoints/week3_recall/runs/` and compared strictly on validation results—higher weighting is never assumed better without empirical validation comparison.
- **Executed Scope:** Only the `1.0x` weighting experiment (`pos_weight_multiplier = 1.0`) was executed under `checkpoints/week3_recall/`; the `1.5x` / `2.0x` comparison runs (`week3_pos_weight_comparison.json`) were not executed.

---

## 5. Validation Selection Criteria & Class 5 Analysis

Implemented in `src/training/metrics.py` (`tune_threshold_recall_constrained`, `analyze_false_negatives`):

- At every candidate epoch, sweep thresholds `0.01`–`0.99` (step `0.01`) on `val.csv` predictions only.
- Select the threshold maximizing **defective-class recall** subject to **`validation accuracy >= 0.92`**.
- **Tie-breaking order:** higher `precision`, then higher `accuracy`, then proximity to `0.50` (and lower `val_loss` across epochs).
- If no threshold satisfies `accuracy >= 0.92`, `accuracy_constraint_satisfied` is explicitly recorded as `false` with a warning rather than silently claiming success.
- Output artifacts under `checkpoints/week3_recall/`:
  - `best_week3_recall.pt`
  - `week3_training_history.json`
  - `week3_validation_threshold_analysis.json` (includes `Class5` false-negative paths, true labels, probabilities, and predictions at `0.50` vs. selected threshold)
  - `week3_experiment_config.json`
  - `week3_pos_weight_comparison.json` (when comparing multipliers)

---

## 6. Test-Set Isolation & Final Evaluation

- Training (`src/training/finetune.py train`) enforces `_validate_non_test_manifests`, rejecting `test.csv` or `Test` source records.
- Final evaluation (`src/training/finetune.py evaluate`) runs **only** after validation selection is complete, loads `best_week3_recall.pt` and its validation-selected threshold, evaluates `data/processed/dagm_1_6/test.csv` once with deterministic transforms, records aggregate + per-class metrics + false-negative paths/probabilities, compares against Week 1 `checkpoints/dagm_1_6/test_evaluation.json`, and writes `checkpoints/week3_recall/week3_test_evaluation.json`.

---

## 7. Known Limitations

- **Synthetic Proxy Benchmark:** DAGM 2007 Classes 1–6 consist of synthetic `512 x 512` grayscale texture patches, **not** real Weave Perfect Apparel garment photography.
- **Execution Record:** The `1.0x` fine-tuning run and final held-out test evaluation have been completed and are documented in [docs/week3_final_report.md](week3_final_report.md); the planned `1.5x`/`2.0x` multiplier comparisons remain unexecuted.
- **Input Resolution Trade-off:** `224 x 224` resizing downsamples `512 x 512` textures and may remain a limiting factor for subtle `Class5`-style defects even under threshold or loss-weight tuning.
