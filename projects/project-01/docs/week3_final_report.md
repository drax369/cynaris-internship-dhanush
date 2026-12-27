# Week 3 Final Report — Recall-Focused ResNet50 Fine-Tuning (DAGM 2007 Classes 1–6)

- **Client:** Weave Perfect Apparel
- **Internship Organization:** Cynaris Solutions
- **Project Scope:** `projects/project-01/` (Week 3 / Recall-Focused Fine-Tuning)
**Benchmark Disclaimer:** All experiments in this report were trained and evaluated exclusively on the public **DAGM 2007** synthetic surface-defect dataset (Classes 1–6), **not** actual Weave Perfect Apparel production garment imagery. These results do **not** establish production readiness.

---

## 1. Project Objective & Week 3 Acceptance Criteria

The Week 3 objective was to continue from the approved Week 1 `ResNet50` binary defect classifier (`0 = non_defective`, `1 = defective`), fine-tune it with emphasis on **defective-class recall**, and report final accuracy, precision, recall, and confusion matrices while preserving all Week 1 artifacts untouched under `checkpoints/dagm_1_6/`.

- **Week 3 Portal Requirement:** *"Fine-tune the model focusing on recall for defective class. Report final accuracy, precision, recall, confusion matrix."*
- **Client Benchmark Targets (applied to DAGM validation/test evaluation):**
  - **Accuracy:** `>= 92.0%` (`0.92`)
  - **Defective-Class Recall:** `>= 91.0%` (`0.91`)
- **Dataset Scope (Unchanged from Week 1):** `6,900` grayscale (`512 x 512`) DAGM 2007 Classes 1–6 images pooled into a binary task (`2,760` train: `2,403` neg / `357` pos; `690` validation: `601` neg / `89` pos; `3,450` held-out official test: `2,996` neg / `454` pos).

---

## 2. Week 1 Baseline & Rationale for Recall-Focused Fine-Tuning

From [docs/week1_final_report.md](week1_final_report.md), `checkpoints/dagm_1_6/training_history.json`, and `checkpoints/dagm_1_6/test_evaluation.json`, the Week 1 baseline (`best_resnet50.pt`, Epoch 10, threshold `0.50`) achieved:

| Split | Samples (`Neg / Pos`) | Accuracy | Precision | Recall | F1 | F2 | FNR | Confusion Matrix `[[TN, FP], [FN, TP]]` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Week 1 Val (`val.csv`)** | 690 (`601 / 89`) | 0.9957 (99.57%) | 1.0000 (100.00%) | 0.9663 (96.63%) | 0.9829 | 0.9729 | 0.0337 | `[[601, 0], [3, 86]]` |
| **Week 1 Test (`test.csv`)** | 3,450 (`2,996 / 454`) | 0.9959 (99.59%) | 0.9955 (99.55%) | 0.9736 (97.36%) | 0.9844 | 0.9779 | 0.0264 | `[[2994, 2], [12, 442]]` |

Although aggregate Week 1 recall already exceeded `91%`, per-class analysis exposed a localized false-negative concentration in **`Class5`**:
- On **validation (`val.csv`)**, **3/3 (`100%`)** false negatives occurred in `Class5` (`11/14` detected, `Recall = 0.7857`, `FNR = 0.2143`).
- On **held-out test (`test.csv`)**, **6/12 (`50%`)** false negatives occurred in `Class5` (`74/80` detected, `Recall = 0.9250`, `FNR = 0.0750`), alongside `3` FNs each in `Class2` and `Class3`.

Week 3 fine-tuning was performed to test whether low-LR fine-tuning paired with explicit recall-constrained validation threshold selection could reduce false negatives further—especially on `Class5`—while keeping validation accuracy `>= 0.92`, and to inspect any resulting precision trade-offs.

---

## 3. Model Initialization, Training Configuration, Augmentation, & Checkpoint Provenance

Sources: `checkpoints/week3_recall/week3_experiment_config.json`, `checkpoints/week3_recall/week3_training_history.json`, and `checkpoints/week3_recall/week3_test_evaluation.json`.

### Checkpoint Provenance
- **Source (Week 1) Checkpoint:** `checkpoints/dagm_1_6/best_resnet50.pt` (Best Epoch `10`)
  - **Source SHA-256:** `8E6C688C4A4636ED20A44B8D0FE091DBD5BDCB8EDDB2D31138C7CDD1A924C9A7`
- **Resumption Method (`src/models/resnet50.py` -> `load_checkpoint_into_classifier`):** Constructed `ResNet50` (`Dropout(0.3) -> Linear(2048, 1)`) with `pretrained=False`, loaded `model_state_dict` via `torch.load` with `strict=True`, and verified restored `fc.1.weight` `(1, 2048)` and `fc.1.bias` `(1,)` tensors matched the Week 1 trained classification head exactly.
- **Week 3 Output Checkpoint:** `checkpoints/week3_recall/best_week3_recall.pt` (`94,366,651` bytes, Best Epoch `3`)
  - **Week 3 SHA-256:** `6756C6D2E4816B8A79A981A734CB4C11EDC94740CD5937AFA4BF055049D2CF15`

### Training Configuration & Weighting Executed
- **Executed Experiment Scope:** Only the **`1.0x` positive-class weighting** experiment was executed (`pos_weight_multiplier = 1.0`). Additional comparison runs discussed in the plan (`1.5x` / `2.0x`) were **not** run.
- **Loss Function:** `BCEWithLogitsLoss(pos_weight=6.73109243697479)` (`base_pos_weight = 2403 / 357`, `effective_pos_weight = 6.73109243697479`).
- **Trainable Layers:** `layer3`, `layer4`, and `fc` unfrozen; earlier layers (`conv1`, `bn1`, `layer1`, `layer2`) frozen with frozen `BatchNorm2d` layers kept in `eval()` mode (`set_stage_eval_modes`).
- **Optimizer & Scheduler:** `AdamW` (`backbone_lr = 2e-5`, `head_lr = 1e-4`, `weight_decay = 1e-4`), `CosineAnnealingLR(T_max=12)`, max `epochs = 12`, early stopping `patience = 5`.
- **Input & Compute:** `224 x 224` RGB-converted grayscale inputs, ImageNet normalization (`mean=(0.485, 0.456, 0.406)`, `std=(0.229, 0.224, 0.225)`), `batch_size = 16`, `grad_accum_steps = 2`, CUDA AMP (`amp_enabled = true`), `num_workers = 2`, `seed = 42`, `deterministic = true`, `device = cuda`.
- **Augmentation Split Discipline (`src/data/dataset.py` -> `DefectTransform`):**
  - **Training (`train.csv`, `2,760` images):** Random horizontal flip (`p=0.5`), random vertical flip (`p=0.5`), uniform 90° orthogonal rotation (`{0°, 90°, 180°, 270°}`), and mild brightness/contrast jitter (`0.10`, `p=0.5`).
  - **Validation (`690` images) & Held-Out Test (`3,450` images):** Deterministic resize + tensor conversion + normalization only; zero random augmentation and zero synthetic validation/test samples.

---

## 4. Actual Training Outcome, Best Epoch, Early Stopping, & Duration

Source: `checkpoints/week3_recall/week3_training_history.json` (plus `epoch0_loaded_baseline` in `week3_validation_threshold_analysis.json`).

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc @ 0.50 | Val Recall @ 0.50 | Selected Thr (`val`) | Val Acc @ Sel | Val Precision @ Sel | Val Recall @ Sel | Val FNR @ Sel | Time |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *0 (Ref)* | — | — | *0.0964* | *0.9957* | *0.9663* | *0.12* | *0.9333* | *0.6617* | *0.9888* | *0.0112* | — |
| 1 | 0.0340 | 0.9975 | 0.2071 | 0.9913 | 0.9326 | 0.02 | 0.9203 | 0.6214 | 0.9775 | 0.0225 | 58.7s |
| 2 | 0.0391 | 0.9975 | 0.1821 | 0.9928 | 0.9438 | 0.03 | 0.9565 | 0.7565 | 0.9775 | 0.0225 | 56.0s |
| **3 (Best)** | **0.0343** | **0.9964** | **0.0979** | **0.9942** | **0.9551** | **0.12** | **0.9348** | **0.6667** | **0.9888** | **0.0112** | **53.2s** |
| 4 | 0.0156 | 0.9989 | 0.1531 | 0.9942 | 0.9551 | 0.02 | 0.9304 | 0.6541 | 0.9775 | 0.0225 | 56.7s |
| 5 | 0.0177 | 0.9978 | 0.2353 | 0.9942 | 0.9551 | 0.05 | 0.9942 | 0.9885 | 0.9663 | 0.0337 | 42.7s |
| 6 | 0.0062 | 0.9996 | 0.2782 | 0.9942 | 0.9551 | 0.50 | 0.9942 | 1.0000 | 0.9551 | 0.0449 | 41.3s |
| 7 | 0.0096 | 0.9989 | 0.2118 | 0.9942 | 0.9551 | 0.01 | 0.9652 | 0.7982 | 0.9775 | 0.0225 | 41.5s |
| 8 | 0.0025 | 1.0000 | 0.2489 | 0.9942 | 0.9551 | 0.03 | 0.9957 | 1.0000 | 0.9663 | 0.0337 | 40.3s |

- **Best Epoch:** **Epoch 3** (`best_val_loss = 0.097898`, selected by validation recall-constrained rank: `accuracy >= 0.92` satisfied, highest recall `0.9888`, tie-broken on precision/accuracy/`-val_loss`).
- **Early Stopping:** Triggered after **Epoch 8** (`stopped_early = true`, `5` consecutive epochs without surpassing Epoch 3). Training metrics reached `1.0000` accuracy / `0.0025` loss by Epoch 8 while validation loss rose from `0.0979` (Epoch 3) to `0.2489` (Epoch 8), showing clear overfitting beyond Epoch 3.
- **Total Training Duration & Peak VRAM:** **`403.119s`** (`~6.72 minutes`) across 8 epochs; peak GPU memory **`602.78 MB`** on `cuda`.

---

## 5. Validation Threshold-Selection Methodology & Results

Source: `checkpoints/week3_recall/week3_validation_threshold_analysis.json`.

### Selection Rule (`tune_threshold_recall_constrained`, `val.csv` Only)
After each candidate epoch and after reloading Best Epoch 3, predictions on `val.csv` (`n = 690`) were swept across thresholds `0.01` to `0.99` (step `0.01`). The selection rule:
1. Retains thresholds satisfying `validation accuracy >= 0.92` (`90` of `99` thresholds qualified; thresholds `0.01`–`0.05` reached `1.0000` recall but were rejected because validation accuracy was `0.8522`–`0.8913 < 0.92`).
2. Maximizes defective-class **recall** among qualifying thresholds (`max recall = 0.988764`, achieved at `0.10`, `0.11`, and `0.12`).
3. Breaks recall ties by higher **precision**, then higher **accuracy**, then proximity to `0.50`:
   - `0.10`: Accuracy `0.9203`, Precision `0.6197`, Recall `0.9888` (`FP = 54`, `FN = 1`)
   - `0.11`: Accuracy `0.9275`, Precision `0.6423`, Recall `0.9888` (`FP = 49`, `FN = 1`)
   - **`0.12` (Selected):** Accuracy `0.9348`, Precision `0.6667`, Recall `0.9888` (`FP = 44`, `FN = 1`)

Threshold **`0.12`** was therefore selected **strictly from `val.csv`** and stored inside `best_week3_recall.pt` before any test-set evaluation occurred.

### Validation Metrics (`val.csv`, Best Epoch 3)

| Operating Threshold | Accuracy | Precision | Recall | F1 | F2 | FNR | `[[TN, FP], [FN, TP]]` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Default `0.50`** | 0.9942 (99.42%) | 1.0000 (100.00%) | 0.9551 (95.51%) | 0.9770 | 0.9637 | 0.0449 | `[[601, 0], [4, 85]]` |
| **Selected `0.12`** | 0.9348 (93.48%) | 0.6667 (66.67%) | 0.9888 (98.88%) | 0.7964 | 0.9016 | 0.0112 | `[[557, 44], [1, 88]]` |

### Validation False-Negative Tracking (`val.csv` — `Class5` Error Analysis)
All `4` validation false negatives at `0.50` belonged to **`Class5`** (`14` defective `Class5` validation images):

| Sample ID | Image Path | True Label | Predicted Prob | Pred @ `0.50` | Pred @ `0.12` |
| --- | --- | ---: | ---: | ---: | ---: |
| `Class5_0599` | `data/raw/Class5/Train/0599.PNG` | 1 | `0.0527` | 0 (FN) | **0 (FN)** |
| `Class5_0817` | `data/raw/Class5/Train/0817.PNG` | 1 | `0.1202` | 0 (FN) | **1 (Recovered)** |
| `Class5_0870` | `data/raw/Class5/Train/0870.PNG` | 1 | `0.1652` | 0 (FN) | **1 (Recovered)** |
| `Class5_1090` | `data/raw/Class5/Train/1090.PNG` | 1 | `0.4858` | 0 (FN) | **1 (Recovered)** |

Moving the validation threshold from `0.50` to `0.12` recovered `3` of the `4` `Class5` misses (`0817`, `0870`, `1090`), raising validation `Class5` recall from `71.43%` (`10/14`) to **`92.86%` (`13/14`)**, while adding `44` false positives—all in `Class5`. *(Note: `0.48` on `val.csv` would already have recovered `Class5_1090` with `0` FPs; recovering `Class5_0817` at `0.1202` forced the threshold down to `0.12`.)*

---

## 6. Held-Out Test Results at `0.50` and Validation-Selected `0.12`

Source: `checkpoints/week3_recall/week3_test_evaluation.json` (`data/processed/dagm_1_6/test.csv`, `3,450` official held-out `Test` images: `2,996` non-defective, `454` defective; inference duration `58.76s` on `cuda`; loss `0.113439`). Threshold `0.12` was **never tuned on test data**; it was loaded directly from the Week 3 checkpoint.

| Operating Point | Accuracy | Precision | Recall | F1 | F2 | FNR | `TN` | `FP` | `FN` | `TP` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Test @ `0.50` (Default)** | **0.9948** (99.48%) | **0.9823** (98.23%) | **0.9780** (97.80%) | **0.9801** | **0.9788** | **0.0220** | 2,988 | 8 | 10 | 444 |
| **Test @ `0.12` (Val-Selected)** | **0.9412** (94.12%) | **0.6946** (69.46%) | **0.9868** (98.68%) | **0.8153** | **0.9102** | **0.0132** | 2,799 | 197 | 6 | 448 |

### Operating-Threshold Trade-Off Summary
- At **`0.12`**, the model achieves the client benchmark targets on held-out test (`94.12% >= 92%` accuracy; `98.68% >= 91%` recall) and reduces missed defects from `10` to `6` (`4` recovered test defects: `Class2_0120` `p=0.2246`, `Class3_0178` `p=0.4995`, `Class5_0043` `p=0.2192`, `Class5_0102` `p=0.1965`).
- However, recovering those **`4` defects** comes at the cost of **`189` extra false alarms** (`FP` jumps from `8` to `197`), collapsing aggregate precision by **28.77 percentage points** (`98.23% -> 69.46%`) and F1 by `16.48` points (`98.01% -> 81.53%`).
- Meanwhile, at **`0.50`**, the Week 3 checkpoint already satisfies both client thresholds (`99.48% >= 92%` accuracy and `97.80% >= 91%` recall) with only `8` false positives (`98.23%` precision).

---

## 7. Aggregate Confusion Matrices (`[[TN, FP], [FN, TP]]`)

### Validation (`val.csv`, `n = 690`: `601` non-defective, `89` defective)
- **At Threshold `0.50`:**
  ```text
  [[601,   0],
   [  4,  85]]
  ```
  (`Accuracy = 0.9942`, `Precision = 1.0000`, `Recall = 0.9551`, `F1 = 0.9770`, `F2 = 0.9637`, `FNR = 0.0449`)
- **At Validation-Selected Threshold `0.12`:**
  ```text
  [[557,  44],
   [  1,  88]]
  ```
  (`Accuracy = 0.9348`, `Precision = 0.6667`, `Recall = 0.9888`, `F1 = 0.7964`, `F2 = 0.9016`, `FNR = 0.0112`)

### Held-Out Test (`test.csv`, `n = 3,450`: `2,996` non-defective, `454` defective)
- **At Threshold `0.50`:**
  ```text
  [[2988,   8],
   [  10, 444]]
  ```
  (`Accuracy = 0.9948`, `Precision = 0.9823`, `Recall = 0.9780`, `F1 = 0.9801`, `F2 = 0.9788`, `FNR = 0.0220`)
- **At Validation-Selected Threshold `0.12`:**
  ```text
  [[2799, 197],
   [   6, 448]]
  ```
  (`Accuracy = 0.9412`, `Precision = 0.6946`, `Recall = 0.9868`, `F1 = 0.8153`, `F2 = 0.9102`, `FNR = 0.0132`)

---

## 8. Per-Class Test Metrics & Confusion Matrices (Classes 1–6)

Source: `checkpoints/week3_recall/week3_test_evaluation.json` (`n = 575` held-out `Test` images per class).

### Held-Out Test @ Default Threshold `0.50`

| Class | Neg / Pos | Accuracy | Precision | Recall | F1 | F2 | FNR | Confusion Matrix `[[TN, FP], [FN, TP]]` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `Class1` | 504 / 71 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | `[[504, 0], [0, 71]]` |
| `Class2` | 491 / 84 | 0.9930 | 1.0000 | 0.9524 | 0.9756 | 0.9615 | 0.0476 | `[[491, 0], [4, 80]]` |
| `Class3` | 491 / 84 | 0.9948 | 1.0000 | 0.9643 | 0.9818 | 0.9712 | 0.0357 | `[[491, 0], [3, 81]]` |
| `Class4` | 507 / 68 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | `[[507, 0], [0, 68]]` |
| **`Class5`** | 495 / 80 | **0.9809** | **0.9059** | **0.9625** | **0.9333** | **0.9506** | **0.0375** | **`[[487, 8], [3, 77]]`** |
| `Class6` | 508 / 67 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | `[[508, 0], [0, 67]]` |

### Held-Out Test @ Validation-Selected Threshold `0.12`

| Class | Neg / Pos | Accuracy | Precision | Recall | F1 | F2 | FNR | Confusion Matrix `[[TN, FP], [FN, TP]]` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `Class1` | 504 / 71 | 0.9983 | 0.9861 | 1.0000 | 0.9930 | 0.9972 | 0.0000 | `[[503, 1], [0, 71]]` |
| `Class2` | 491 / 84 | 0.9948 | 1.0000 | 0.9643 | 0.9818 | 0.9712 | 0.0357 | `[[491, 0], [3, 81]]` |
| `Class3` | 491 / 84 | 0.9965 | 1.0000 | 0.9762 | 0.9880 | 0.9809 | 0.0238 | `[[491, 0], [2, 82]]` |
| `Class4` | 507 / 68 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | `[[507, 0], [0, 68]]` |
| **`Class5`** | 495 / 80 | **0.6574** | **0.2873** | **0.9875** | **0.4451** | **0.6639** | **0.0125** | **`[[299, 196], [1, 79]]`** |
| `Class6` | 508 / 67 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | `[[508, 0], [0, 67]]` |

### Remaining Held-Out Test False Negatives @ `0.12` (`6` total across `454` defective images)
- `Class2`: `3` FNs (`Class2_0248` `p=0.0003`, `Class2_0397` `p=0.0039`, `Class2_0488` `p=0.0002`)
- `Class3`: `2` FNs (`Class3_0231` `p=0.0007`, `Class3_0496` `p=0.0524`)
- `Class5`: `1` FN (`Class5_0329` `p=0.0075`)

*(For completeness on validation at `0.12`, Classes `1`, `2`, `3`, `4`, and `6` all scored `1.0000` across accuracy, precision, recall, F1, and F2 with `0` FPs and `0` FNs, while `Class5` scored `0.6087` accuracy, `0.2281` precision, `0.9286` recall, `[[57, 44], [1, 13]]`.)*

---

## 9. Detailed `Class5` False-Positive Analysis

Lowering the global threshold to `0.12` resulted in a heavy concentration of false positives in **`Class5`**:

1. **False Positives Concentrated Almost Entirely in `Class5` (Measured Observations):**
   - **Validation (`0.12`):** **`44 / 44` (`100.0%`)** of all validation false positives occurred in `Class5` (`44` out of `101` non-defective `Class5` validation images, a **43.56% false-positive rate** on clean `Class5` samples, compared with `0` at threshold `0.50`).
   - **Held-Out Test (`0.50`):** All **`8 / 8` (`100.0%`)** test false positives at the default `0.50` threshold also occurred in `Class5` (`1.62%` of clean `Class5` samples vs `1` in Week 1).
   - **Held-Out Test (`0.12`):** **`196 / 197` (`99.49%`)** of all test false positives occurred in `Class5` (`196` out of `495` non-defective `Class5` test images, a **39.60% false-positive rate**), leaving `Class5` test precision at **`28.73%`** (`79 TP` vs `196 FP`) and `Class5` accuracy at **`65.74%`**. Outside `Class5`, only `1` FP occurred across all `2,501` negative samples of Classes `1–4` & `6` (`Class1`: `1` FP; Classes `2, 3, 4, 6`: `0` FPs).
2. **Aggregate Accuracy Masks `Class5` Degradation (Measured Observation):** Because `Class5` makes up only `1/6` (`575 / 3,450`) of the test set, `99.48%–100.00%` accuracy on Classes `1, 2, 3, 4, 6` pulls aggregate test accuracy up to `94.12%`—obscuring that nearly **4 out of 10 non-defective `Class5` images** were falsely flagged at `0.12`.
3. **Observed Behavior and Interpretation:**
   - *Measured behavior:* Lowering the decision threshold from `0.50` to `0.12` increased `Class5` held-out test false positives from `8` to `196` (and validation false positives from `0` to `44`), while adding `1` false positive on the held-out test set outside Class5 (in Class1).
   - *Experimental settings (not proof of cause):* Week 3 fine-tuning used `BCEWithLogitsLoss(pos_weight=6.7311)` and selected a single global threshold (`0.12`) strictly using `val.csv` predictions across all six pooled classes. Those documented training and thresholding settings describe the experiment setup and do not by themselves prove why `Class5` triggered `196` test false positives at `0.12`.
   - *Unverified root cause:* Because per-sample false-positive filenames and predicted probabilities were not persisted, the underlying visual characteristics or probability-distribution cause of these `Class5` false positives has not been verified.
4. **Logged Error-Artifact Note:** `week3_test_evaluation.json` records exact per-class FP totals (`196` in `Class5`, `1` in `Class1`) and full per-image paths/probabilities for all false negatives, but does **not** persist individual filenames or scores for the `197` false positives.

---

## 10. Week 1 vs. Week 3 Comparison

### Aggregate Benchmark Comparison

| Metric | Week 1 Val (`0.50`) | Week 3 Val (`0.50`) | Week 3 Val (`0.12`) | Week 1 Test (`0.50`) | Week 3 Test (`0.50`) | Week 3 Test (`0.12`) | Delta (W3 `@0.12` vs W1 `@0.50` Test) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Accuracy** | 0.9957 | 0.9942 | 0.9348 | 0.9959 | 0.9948 | 0.9412 | **-0.0548** (-5.48 pp) |
| **Precision** | 1.0000 | 1.0000 | 0.6667 | 0.9955 | 0.9823 | 0.6946 | **-0.3009** (-30.09 pp) |
| **Recall** | 0.9663 | 0.9551 | 0.9888 | 0.9736 | 0.9780 | 0.9868 | **+0.0132** (+1.32 pp) |
| **F1** | 0.9829 | 0.9770 | 0.7964 | 0.9844 | 0.9801 | 0.8153 | **-0.1691** (-16.91 pp) |
| **F2** | 0.9729 | 0.9637 | 0.9016 | 0.9779 | 0.9788 | 0.9102 | **-0.0677** (-6.77 pp) |
| **FNR** | 0.0337 | 0.0449 | 0.0112 | 0.0264 | 0.0220 | 0.0132 | **-0.0132** (-1.32 pp) |
| **CM `[[TN,FP],[FN,TP]]`** | `[[601,0],[3,86]]` | `[[601,0],[4,85]]` | `[[557,44],[1,88]]` | `[[2994,2],[12,442]]` | `[[2988,8],[10,444]]` | `[[2799,197],[6,448]]` | `FP +195`, `FN -6` |

### `Class5` & Weight-Update Attribution
- **`Class5` Test Shift:** Week 1 `@ 0.50` (`[[494, 1], [6, 74]]`, `Recall=0.9250`, `Precision=0.9867`) -> Week 3 `@ 0.50` (`[[487, 8], [3, 77]]`, `Recall=0.9625`, `Precision=0.9059`) -> Week 3 `@ 0.12` (`[[299, 196], [1, 79]]`, `Recall=0.9875`, `Precision=0.2873`).
- **Effect of Weight Fine-Tuning vs. Thresholding (`epoch0_loaded_baseline`):** Before any Epoch 1 weight updates, applying threshold `0.12` directly to the loaded Week 1 model on `val.csv` produced `[[556, 45], [1, 88]]` (`Acc = 0.9333`, `P = 0.6617`, `R = 0.9888`), compared to `[[557, 44], [1, 88]]` (`Acc = 0.9348`, `P = 0.6667`, `R = 0.9888`) after Week 3 Epoch 3 fine-tuning. Thus, **most of the validation recall increase came from lowering the decision threshold (`0.50 -> 0.12`)** rather than fine-tuning weight updates alone, although Epoch 3 fine-tuning did raise test recall at `0.50` slightly (`0.9736 -> 0.9780`) and shifted `1` validation TN back above `0.12`.

---

## 11. Limitations, Production Implications, & Recommended Next Steps

### Limitations
1. **Synthetic Proxy Dataset (Not Client Garments):** DAGM 2007 Classes 1–6 are synthetic `512 x 512` grayscale texture patches, not real Weave Perfect Apparel garments (colored weaves, seams, prints, lighting glare, folds, or real textile defects). **Do not infer production garment performance from DAGM results.**
2. **Severe Precision Collapse on Hard Texture (`Class5`) at `0.12`:** A `39.60%` false-positive rate (`28.73%` precision) on `Class5` test samples would generate excessive false rejects.
3. **Unexplored Weighting & Resolution Baselines:** Only `pos_weight_multiplier = 1.0` at `224 x 224` was executed in Week 3; `1.5x`/`2.0x` loss weighting and higher input resolutions (`384 x 384` / `512 x 512`) remain untested.
4. **Incomplete False-Positive Sample Logs:** `week3_test_evaluation.json` records `Class5` FP counts (`196`) but not individual FP file paths/probabilities for post-hoc visual inspection.

### Production Implications
- **Scope of the `39.60%` False-Positive Figure:** The `39.60%` (`196 / 495`) false-positive rate applies **only** to non-defective `Class5` images in the held-out synthetic DAGM benchmark at threshold `0.12`. It must **not** be interpreted as a production scrap rate, re-inspection rate, or expected error rate for any real Weave Perfect Apparel fabric family. Instead, it serves as a benchmark warning that the recall-focused threshold (`0.12`) creates a substantial false-positive burden on `Class5` (`196` test FPs, `28.73%` precision).
- **Untested Operational Hypothesis for Future Evaluation (Not Validated):** On the DAGM test set, threshold `0.50` recorded `99.48%` accuracy, `98.23%` precision, `97.80%` recall, and `8` FPs. As an **untested operational hypothesis for future evaluation** (not a validated recommendation), one could test a two-threshold triage workflow—routing `>= 0.50` to reject, `[0.12, 0.50)` to human review, and `< 0.12` to pass. However, this report contains **no** operator trial, production-line validation, or measured evidence that such a workflow balances inspection cost and defect capture.

### Recommended Next Steps
1. **Higher-Resolution Training (`384 x 384` or `512 x 512`):** Avoid `5x` pixel-area downsampling from `512 x 512` to `224 x 224`, which likely attenuates subtle `Class5` defect features.
2. **False-Positive Image Logging & Difficulty Weighting:** Log FP paths/scores alongside FNs in evaluation reports and investigate focal loss / hard-negative mining or higher-resolution retraining to improve probability separability on `Class5` without tanking precision.
3. **Pos-Weight & Calibration Ablation (Optional on DAGM):** Run `--compare-multipliers 1.0 1.5` or probability calibration (e.g., temperature scaling) before concluding proxy-benchmark optimization.
4. **Weave Perfect Apparel Domain Onboarding:** Once labeled client garment images arrive, retrain from scratch/transfer on real fabric classes and recalibrate operating thresholds against client false-negative vs. false-positive cost ratios before any deployment consideration.
