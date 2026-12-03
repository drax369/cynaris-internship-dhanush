# Week 1 Final Report — Garment Defect Detection (DAGM 2007 Classes 1–6)

**Client:** Weave Perfect Apparel
**Internship Organization:** Cynaris Solutions
**Project Scope:** `projects/project-01` (Week 1 / Checkpoint 1)

---

## 1. Project Objective & Binary Classification Scope

The goal of this Week 1 milestone is to build, validate, and benchmark a reproducible PyTorch binary image classification pipeline (`0 = non_defective`, `1 = defective`) as an initial technical foundation for garment defect detection, with particular emphasis on **reducing false negatives** (defective items misclassified as non-defective).

Because the official Weave Perfect Apparel client dataset has not yet been received, Week 1 experiments were developed and benchmarked using the public **DAGM 2007** synthetic textured surface defect dataset (development **Classes 1–6**). Here, DAGM Classes 1–6 are six distinct source texture classes pooled into one binary classification dataset (`0 = non_defective`, `1 = defective`), not six predicted defect categories. Competition Classes 7–10 were strictly excluded.

---

## 2. Official Dataset Source & Checksum Verification

- **Benchmark:** DAGM 2007 (*Weakly Supervised Learning for Industrial Optical Inspection*)
- **Source:** Official Zenodo record `https://zenodo.org/records/8086136`
- **Archives Used (`data/raw/Class1.zip` – `Class6.zip`):**

| Archive | Size (Bytes) | Verified MD5 Checksum |
| --- | ---: | --- |
| `Class1.zip` | 267,943,772 | `9ed7f0480aea9bd0a83b429a17e3e750` |
| `Class2.zip` | 228,042,837 | `024f1f6c6d11d72ee12f19dcc98aa3d8` |
| `Class3.zip` | 202,923,699 | `57a337e93e38c71e01d15770e252f46d` |
| `Class4.zip` | 196,885,903 | `d6852ae3667db59e6a4d586d98633540` |
| `Class5.zip` | 215,005,526 | `463a932d87a5c0e02ee10cdb3265c318` |
| `Class6.zip` | 260,830,045 | `40ba70f232fe1cb891a46c1b77dc4940` |

*(Original `Class1.zip` SHA-256: `eaa6531c468dfe71d06ac38cbbcc8f92aafe4bfcac2590cbc8d54482fb696e84`.)*

---

## 3. Dataset Description & Exact Split Distributions (`6,900` Images)

All `6,900` images across Classes 1–6 are `512 x 512` single-channel grayscale (`L` mode) `.PNG` images, accompanied by `900` binary `512 x 512` weak defect masks (`*_label.PNG`) for the `900` defective samples (`6,000` non-defective overall).

Using `src/data/prepare_dataset.py` (`seed=42`, `val_ratio=0.2`), only each class's official `Train` split was pooled and stratified jointly by `(dagm_class, label)` into `data/processed/dagm_1_6/train.csv` (80%) and `val.csv` (20%). All official `Test` images were exported separately to `data/processed/dagm_1_6/test.csv` and kept untouched until final evaluation. Sample IDs were namespaced (`Class{k}_{id}`) to prevent collisions across classes.

| Class | Train (`80%` of `Train`) | Val (`20%` of `Train`) | Test (Held-Out `Test`) | Total |
| --- | ---: | ---: | ---: | ---: |
| `Class1` | 460 (397 neg / 63 def, 13.70%) | 115 (99 neg / 16 def, 13.91%) | 575 (504 neg / 71 def, 12.35%) | 1,150 |
| `Class2` | 460 (407 neg / 53 def, 11.52%) | 115 (102 neg / 13 def, 11.30%) | 575 (491 neg / 84 def, 14.61%) | 1,150 |
| `Class3` | 460 (407 neg / 53 def, 11.52%) | 115 (102 neg / 13 def, 11.30%) | 575 (491 neg / 84 def, 14.61%) | 1,150 |
| `Class4` | 460 (394 neg / 66 def, 14.35%) | 115 (99 neg / 16 def, 13.91%) | 575 (507 neg / 68 def, 11.83%) | 1,150 |
| `Class5` | 460 (404 neg / 56 def, 12.17%) | 115 (101 neg / 14 def, 12.17%) | 575 (495 neg / 80 def, 13.91%) | 1,150 |
| `Class6` | 460 (394 neg / 66 def, 14.35%) | 115 (98 neg / 17 def, 14.78%) | 575 (508 neg / 67 def, 11.65%) | 1,150 |
| **Total** | **2,760** (**2,403** / **357**, **12.93%**) | **690** (**601** / **89**, **12.90%**) | **3,450** (**2,996** / **454**, **13.16%**) | **6,900** |

*(The initial single-class baseline manifests under `data/processed/{train,val,test}.csv` for Class 1 remain preserved separately: `460` train, `115` val, `575` test.)*

---

## 4. Preprocessing & Training Augmentation Methodology

Implemented in `src/data/dataset.py` via `DefectTransform` and `DAGMDefectDataset`:

- **Augmentation History & Scope:**
  - The original Class 1-only baseline was trained before the expanded augmentation pipeline (`DefectTransform` with 90° rotations, brightness/contrast jitter, and joint mask alignment) was added.
  - The expanded Classes 1–6 model used the documented training augmentations below: out of the `6,900` prepared and split images, the `2,760` training images received random training-time augmentation, while the `690` validation and `3,450` test images were processed deterministically without random augmentation.
- **Input Conversion & Normalization:** Grayscale `'L'` images are converted to 3-channel `'RGB'`, resized to `224 x 224` (`BILINEAR`), converted to tensors, and normalized using ImageNet statistics: `mean=(0.485, 0.456, 0.406)`, `std=(0.229, 0.224, 0.225)`.
- **Training-Only Augmentations (`is_train=True`, `2,760` Training Images):**
  - Random horizontal flip (`p=0.5`)
  - Random vertical flip (`p=0.5`)
  - Discrete orthogonal 90° rotation (`{0°, 90°, 180°, 270°}`, uniform `p=0.25` each) — lossless grid rotation avoiding corner padding or edge clipping of boundary-touching defects
  - Mild photometric brightness & contrast jitter (`brightness=0.10`, `contrast=0.10`, `p=0.5`, applied to images only; hue/saturation disabled)
- **Joint Image–Mask Alignment:** When `return_mask=True`, flips and 90° rotations are applied identically to image and mask using `NEAREST` interpolation for masks (`{0.0, 1.0}` preserved).
- **Validation & Test Determinism (`is_train=False`, `690` Val + `3,450` Test Images):** Strictly deterministic resize + tensor conversion + normalization with zero random augmentation.

---

## 5. Model Architecture & Transfer-Learning Configuration

Implemented in `src/models/resnet50.py` and `src/training/train.py`:

- **Backbone & Weights:** `torchvision.models.resnet50` initialized with `ResNet50_Weights.IMAGENET1K_V2` (`TORCH_HOME` configured locally inside `.cache/torch/`).
- **Classification Head:** Replaced the 1000-class `fc` layer (`2048` features) with `Dropout(p=0.3) -> Linear(2048, 1)` outputting a single raw defect logit.
- **Loss & Imbalance Handling:** `BCEWithLogitsLoss(pos_weight=6.7311)` computed dynamically from `train.csv` (`2,403 / 357`).
- **Two-Stage Schedule:**
  - **Stage 1 — Warmup (Epochs 1–3):** Freeze backbone (`conv1`, `bn1`, `layer1`–`layer4`), train `fc` head only (`AdamW`, `lr=1e-3`, `weight_decay=1e-4`).
  - **Stage 2 — Fine-Tuning (Epochs 4+):** Unfreeze `layer3`, `layer4`, and `fc` with differential learning rates (`backbone_lr=1e-4`, `head_lr=5e-4`), `CosineAnnealingLR`, and earlier frozen `BatchNorm2d` layers kept in `eval()` mode.
- **Compute & Reproducibility Settings:** `batch_size=16`, `grad_accum_steps=2` (effective batch size `32`), CUDA mixed precision (`torch.amp` FP16 + `GradScaler`), `seed=42`, deterministic cuDNN settings, max `epochs=30`, early stopping `patience=6` (on fine-tuning `val_loss`), and `val.csv`-only F2 threshold sweep (`0.01`–`0.99`, tie-breaking toward higher recall).

---

## 6. Training History, Best Epoch, & Threshold Selection

Source: `checkpoints/dagm_1_6/training_history.json`. Early stopping triggered after **Epoch 16** (6 consecutive fine-tuning epochs without improving on Epoch 10's lowest validation loss).

| Epoch | Stage | Train Loss | Val Loss | Val Precision | Val Recall | Val F1 | Val F2 | Val FNR | Peak VRAM | Time |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | warmup | 1.1332 | 1.0574 | 0.335 | 0.607 | 0.432 | 0.522 | 0.393 | 195.6 MB | 51.1s |
| 2 | warmup | 1.0033 | 0.9836 | 0.432 | 0.573 | 0.493 | 0.538 | 0.427 | 195.6 MB | 47.0s |
| 3 | warmup | 0.9482 | 0.9435 | 0.531 | 0.584 | 0.556 | 0.573 | 0.416 | 195.6 MB | 45.6s |
| 4 | finetune | 0.7969 | 0.3060 | 1.000 | 0.865 | 0.928 | 0.889 | 0.135 | 603.8 MB | 45.2s |
| 5 | finetune | 0.2172 | 0.2960 | 0.905 | 0.854 | 0.879 | 0.864 | 0.146 | 603.8 MB | 45.0s |
| 6 | finetune | 0.1401 | 0.1346 | 0.966 | 0.955 | 0.960 | 0.957 | 0.045 | 603.8 MB | 36.2s |
| 7 | finetune | 0.0891 | 0.1808 | 0.988 | 0.899 | 0.941 | 0.915 | 0.101 | 603.8 MB | 36.7s |
| 8 | finetune | 0.0775 | 0.1454 | 1.000 | 0.910 | 0.953 | 0.927 | 0.090 | 603.8 MB | 36.3s |
| 9 | finetune | 0.0650 | 0.1011 | 0.988 | 0.955 | 0.971 | 0.962 | 0.045 | 603.8 MB | 35.6s |
| **10** | **finetune** | **0.0729** | **0.0964** | **1.000** | **0.966** | **0.983** | **0.973** | **0.034** | **603.8 MB** | **36.1s** |
| 11 | finetune | 0.0540 | 0.1689 | 1.000 | 0.921 | 0.959 | 0.936 | 0.079 | 603.8 MB | 38.9s |
| 12 | finetune | 0.0222 | 0.3493 | 1.000 | 0.944 | 0.971 | 0.955 | 0.056 | 603.8 MB | 38.2s |
| 13 | finetune | 0.0468 | 0.1448 | 1.000 | 0.944 | 0.971 | 0.955 | 0.056 | 603.8 MB | 36.6s |
| 14 | finetune | 0.0521 | 0.2023 | 0.955 | 0.944 | 0.949 | 0.946 | 0.056 | 603.8 MB | 39.6s |
| 15 | finetune | 0.0573 | 0.1401 | 1.000 | 0.955 | 0.977 | 0.964 | 0.045 | 603.8 MB | 45.2s |
| 16 | finetune | 0.0172 | 0.2270 | 1.000 | 0.955 | 0.977 | 0.964 | 0.045 | 603.8 MB | 38.3s |

- **Best Epoch:** **10** (`best_val_loss = 0.096414`)
- **Early Stopping:** Triggered at **Epoch 16**
- **Selected Decision Threshold:** **`0.50`** (selected on `val.csv` via `0.01`–`0.99` F2 sweep; default `0.50` matched the F2-optimal operating point)

---

## 7. Aggregate Validation & Held-Out Test Metrics + Confusion Matrices

Sources: `checkpoints/dagm_1_6/training_history.json` (`val.csv`) and `checkpoints/dagm_1_6/test_evaluation.json` (`test.csv`).

| Split | Samples (`Neg / Pos`) | Threshold | Loss | Accuracy | Precision | Recall | F1 | F2 | FNR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Validation (`val.csv`)** | 690 (`601 / 89`) | 0.50 | 0.0964 | 0.9957 | 1.0000 | 0.9663 | 0.9829 | 0.9729 | 0.0337 |
| **Held-Out Test (`test.csv`)** | 3,450 (`2,996 / 454`) | 0.50 | 0.0973 | 0.9959 | 0.9955 | 0.9736 | 0.9844 | 0.9779 | 0.0264 |

### Confusion Matrices (`[[TN, FP], [FN, TP]]`)

- **Validation (`val.csv`, 690 samples):**
  ```text
  [[601,   0],
   [  3,  86]]
  ```
  (`TN=601`, `FP=0`, `FN=3`, `TP=86`)

- **Held-Out Test (`test.csv`, 3,450 samples):**
  ```text
  [[2994,   2],
   [  12, 442]]
  ```
  (`TN=2,994`, `FP=2`, `FN=12`, `TP=442`)

*(Reference: The earlier Class 1-only baseline achieved `1.0000` across all metrics on Class 1 `val.csv` (`[[99, 0], [0, 16]]`) and Class 1 `test.csv` (`[[504, 0], [0, 71]]`), saved separately in `checkpoints/best_resnet50.pt`.)*

---

## 8. Per-Class Validation & Held-Out Test Metrics (Classes 1–6 @ Threshold `0.50`)

### Validation Split (`val.csv`, `n = 115` per class)

| Class | Neg / Pos | Accuracy | Precision | Recall | F1 | F2 | FNR | Confusion Matrix `[[TN, FP], [FN, TP]]` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `Class1` | 99 / 16 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | `[[99, 0], [0, 16]]` |
| `Class2` | 102 / 13 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | `[[102, 0], [0, 13]]` |
| `Class3` | 102 / 13 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | `[[102, 0], [0, 13]]` |
| `Class4` | 99 / 16 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | `[[99, 0], [0, 16]]` |
| `Class5` | 101 / 14 | 0.9739 | 1.0000 | 0.7857 | 0.8800 | 0.8209 | 0.2143 | `[[101, 0], [3, 11]]` |
| `Class6` | 98 / 17 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | `[[98, 0], [0, 17]]` |

### Held-Out Test Split (`test.csv`, `n = 575` per class)

| Class | Neg / Pos | Accuracy | Precision | Recall | F1 | F2 | FNR | Confusion Matrix `[[TN, FP], [FN, TP]]` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `Class1` | 504 / 71 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | `[[504, 0], [0, 71]]` |
| `Class2` | 491 / 84 | 0.9948 | 1.0000 | 0.9643 | 0.9818 | 0.9712 | 0.0357 | `[[491, 0], [3, 81]]` |
| `Class3` | 491 / 84 | 0.9948 | 1.0000 | 0.9643 | 0.9818 | 0.9712 | 0.0357 | `[[491, 0], [3, 81]]` |
| `Class4` | 507 / 68 | 0.9983 | 0.9855 | 1.0000 | 0.9927 | 0.9971 | 0.0000 | `[[506, 1], [0, 68]]` |
| `Class5` | 495 / 80 | 0.9878 | 0.9867 | 0.9250 | 0.9548 | 0.9367 | 0.0750 | `[[494, 1], [6, 74]]` |
| `Class6` | 508 / 67 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | `[[508, 0], [0, 67]]` |

---

## 9. False-Negative Analysis (Highlighting `Class5`)

- **Validation FNs (`3` total):** All `3/3` validation false negatives occurred in **`Class5`** (`11/14` defective images detected; `Recall = 0.7857`, `FNR = 0.2143`). Every other class achieved `0` validation false negatives.
- **Test FNs (`12` total across `454` defective test samples):**
  - **`Class5`:** **`6` FNs** out of `80` defective samples (`Recall = 0.9250`, `FNR = 0.0750`, plus `1` FP) — accounting for **50% (`6/12`) of all held-out false negatives**.
  - **`Class2` & `Class3`:** `3` FNs each out of `84` defective samples (`Recall = 0.9643`, `FNR = 0.0357`, `0` FPs).
  - **`Class1`, `Class4`, `Class6`:** `0` FNs (`Recall = 1.0000`, `FNR = 0.0000`).
- **Interpretation:** Evaluating only aggregate binary accuracy (`99.59%`) would mask that `Class5` exhibits an FNR (`7.50%` test, `21.43%` validation) noticeably higher than the remaining classes. One likely structural factor is that `224 x 224` resizing downsamples `512 x 512` inputs by more than `5x` in pixel area, which can attenuate fine-grained or low-contrast defects on challenging texture backgrounds. Testing higher input resolutions (e.g., `384 x 384` or `512 x 512`) or class-difficulty-aware sampling is a logical next experiment once client data or Week 2 iterations begin.

---

## 10. Dataset Integrity & Leakage Audit Findings

Verified across all `6,900` images and `900` defect masks in `data/processed/dagm_1_6/{train,val,test}.csv`:

- **Missing / Corrupted Files:** `0` missing images, `0` corrupted images, `0` missing masks, `0` corrupted masks. All `6,900` images and `900` masks decoded cleanly at `(512, 512)` grayscale (`L`).
- **Exclusions:** `0` `Thumbs.db` files extracted; `0` competition Classes 7–10 extracted or included.
- **Exact Duplicates (Within & Across Splits):** `0` duplicate `sample_id`, `image_path`, raw file SHA-256, decoded pixel SHA-256, or 90°/180°/270° rotated/flipped pixel SHA-256 across `train`, `val`, and `test`.
- **Near-Duplicate Check:** Vectorized `32 x 32` normalized cosine similarity and `64-bit` dHash flagged low-frequency illumination similarity in `Class3` and `Class4`; inspecting **every** `cos >= 0.95` cross-split pair (`29` `train-val`, `95` `train-test`, `25` `val-test`) at full `512 x 512` resolution confirmed `min_512_MAE >= 13.33` (`13.33`–`13.95` grayscale levels) and `max_512_corr <= 0.6070`. **Conclusion: `0` data leakage.**
- **Automated Test Suite:** `19/19` unit and smoke tests passing (`tests/test_dataset.py`, `tests/test_training.py`, `tests/test_augmentations.py`, `tests/test_multiclass.py`).

---

## 11. Hardware, Runtime, & Checkpoint Details

- **Environment:** WSL2 `.venv-wsl` (`Python 3.12.3`, `torch 2.11.0+cu128`, `torchvision 0.26.0+cu128`, `numpy 2.5.4`, `pillow 13.0.0`)
- **GPU:** `NVIDIA GeForce RTX 4050 Laptop GPU` (`6.0 GB` VRAM)
- **Training Duration & Peak VRAM:** `666.43s` across 16 epochs; peak GPU memory **`603.78 MB`** (`195.6 MB` warmup, `603.8 MB` fine-tuning)
- **Held-Out Test Inference Time:** **`54.366s`** across `3,450` images on `cuda` (~`15.76 ms/image` including DataLoader I/O)
- **DAGM 1–6 Model Checkpoint:**
  - **Path:** `checkpoints/dagm_1_6/best_resnet50.pt` (`94,364,451` bytes)
  - **SHA-256:** `8E6C688C4A4636ED20A44B8D0FE091DBD5BDCB8EDDB2D31138C7CDD1A924C9A7`
  - **Training History:** `checkpoints/dagm_1_6/training_history.json` (`30,198` bytes)
  - **Test Report:** `checkpoints/dagm_1_6/test_evaluation.json`
- **Preserved Class 1 Baseline Checkpoint:**
  - **Path:** `checkpoints/best_resnet50.pt` (`94,362,211` bytes)
  - **SHA-256:** `B527A5DC2FF6F1F6AF31EB13DA9261A9A7D86F1626E1D269C12F740EE213DC04`

---

## 12. Limitations & Scope Disclaimer

1. **Synthetic Proxy Domain Only:** DAGM 2007 Classes 1–6 consist of synthetic `512 x 512` grayscale texture patches, **not** real Weave Perfect Apparel garment photographs.
2. **Not Production-Ready:** Strong DAGM benchmark metrics (`99.59%` test accuracy, `2.64%` FNR) **do not establish real-garment defect detection performance**. Real garment production lines introduce color/print variations, fabric weaves, seams, folds, shadows, camera optics, motion blur, and defect categories absent from DAGM 2007.
3. **Client Validation Required:** Full retraining, domain validation, and threshold recalibration on labeled Weave Perfect Apparel garment images are mandatory before any production use.

---

## 13. Proposed Deployment Considerations (Future Plan — Not Completed)

The following steps are proposed for subsequent project phases once client garment data is received (no deployment has been performed):

1. **Client Data Onboarding & Domain Validation:** Collect labeled RGB garment images across Weave Perfect Apparel's real fabric types, lighting setups, and defect classes; establish stratified splits with strict batch/garment-level leakage checks.
2. **Higher-Resolution & Focal/FNR Tuning:** Benchmark `384 x 384` or `512 x 512` inputs (respecting 6 GB VRAM via AMP) and per-defect-category error analysis to address subtle defects similar to DAGM `Class5`.
3. **Threshold & Cost Calibration:** Calibrate the decision threshold on client validation data according to Weave Perfect Apparel's false-negative vs. false-positive inspection cost.
4. **Model Export & Serving Latency:** Export the client-validated model to `ONNX` / `TorchScript` (`models/`), benchmark edge/workstation throughput, and wrap with deterministic preprocessing matching `is_train=False`.
5. **Human-in-the-Loop Triage & Monitoring:** Route borderline scores (`[threshold - margin, threshold + margin]`) for operator review and monitor camera/lighting drift and post-deployment FNR over time.
