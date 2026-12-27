# Weave Perfect Apparel — Garment Defect Detection

## 1. Project Overview

This project develops a PyTorch binary image classification system (`non_defective` vs. `defective`) for **Weave Perfect Apparel** (Cynaris Solutions AI/ML Internship, Project 1), focusing on reducing **false negatives** (defective garments misclassified as non-defective).

Because the official client garment dataset has not yet been received, Week 1 experiments were built and benchmarked on the public **DAGM 2007** surface-defect benchmark (baseline **Class 1** followed by expanded development **Classes 1–6**). Competition Classes 7–10 were excluded.

## 2. Project Objectives

- Prepare, verify, and audit defect image datasets with strict train/validation/test isolation.
- Build a reproducible preprocessing and mask-aligned training augmentation pipeline.
- Train and fine-tune a `ResNet50` binary defect classifier under 6 GB GPU VRAM constraints.
- Evaluate aggregate and per-class performance using Accuracy, Precision, Recall, F1, F2, FNR, and confusion matrices.
- Document proxy-dataset limitations transparently and plan client-domain validation.

## 3. Technology Stack

- Python (`3.12.3` in `.venv-wsl`)
- PyTorch (`2.11.0+cu128`) & Torchvision (`0.26.0+cu128`)
- `ResNet50` (`IMAGENET1K_V2` pretrained weights)
- NumPy (`2.5.4`), Pillow (`13.0.0`), Python standard library (`csv`, `json`, `zipfile`, `unittest`)

## 4. Project Structure

- `data/`: Raw Zenodo archives/extracted images (`data/raw/`) and stratified CSV manifests (`data/processed/`, `data/processed/dagm_1_6/`).
- `src/`: Modular data preparation, `DAGMDefectDataset`, `DefectTransform`, `ResNet50` model, training, metrics, and evaluation code.
- `checkpoints/`: Saved checkpoints, training histories, and evaluation JSONs (`checkpoints/` for Class 1 baseline; `checkpoints/dagm_1_6/` for Classes 1–6).
- `tests/`: Automated `unittest` validation suites (`test_dataset.py`, `test_training.py`, `test_augmentations.py`, `test_multiclass.py`).
- `docs/`: Week 1 final technical report ([docs/week1_final_report.md](docs/week1_final_report.md)).
- `models/`, `notebooks/`: Reserved directories for exported artifacts and exploration.

## 5. Environment Setup

Activate the WSL virtual environment:

```bash
source .venv-wsl/bin/activate
```

Run the automated test suite (runs offline without downloading pretrained weights):

```bash
python -m unittest discover -s tests -v
```

*(Note: `requirements.txt` lists extended exploration dependencies; core Week 1 training, augmentation, evaluation, and all 19 tests run directly with the installed `.venv-wsl` environment without extra installs.)*

## 6. Datasets (DAGM 2007 Proxy Benchmarks)

- **Source:** DAGM 2007 Symposium (*Weakly Supervised Learning for Industrial Optical Inspection*, Zenodo record `8086136`), development **Classes 1–6** (`512 x 512` grayscale `'L'` `.PNG` images + binary defect masks).
- **Split Policy (`src/data/prepare_dataset.py`, `seed=42`):**
  - Only official `Train` images are split 80/20 (stratified by `(dagm_class, label)` for Classes 1–6) into `train.csv` and `val.csv`.
  - Official `Test` images remain completely isolated in `test.csv` for final evaluation only.
  - Sample IDs in `dagm_1_6/` are namespaced (`Class{k}_{id}`) to avoid collisions across classes; `Thumbs.db` files are ignored.

### Class 1 Baseline Manifests (`data/processed/`)

| Manifest | Source Split | Total | Non-Defective (`0`) | Defective (`1`) | Defect Masks |
| --- | --- | ---: | ---: | ---: | ---: |
| `data/processed/train.csv` | `Train` (80%) | 460 | 397 (86.30%) | 63 (13.70%) | 63 |
| `data/processed/val.csv` | `Train` (20%) | 115 | 99 (86.09%) | 16 (13.91%) | 16 |
| `data/processed/test.csv` | `Test` (held-out) | 575 | 504 (87.65%) | 71 (12.35%) | 71 |

### Expanded Classes 1–6 Manifests (`data/processed/dagm_1_6/`, `6,900` Images Total)

| Split Manifest | Total | Non-Defective (`0`) | Defective (`1`) | Defect Masks |
| --- | ---: | ---: | ---: | ---: |
| `data/processed/dagm_1_6/train.csv` | 2,760 | 2,403 (87.07%) | 357 (12.93%) | 357 |
| `data/processed/dagm_1_6/val.csv` | 690 | 601 (87.10%) | 89 (12.90%) | 89 |
| `data/processed/dagm_1_6/test.csv` | 3,450 | 2,996 (86.84%) | 454 (13.16%) | 454 |

- **Integrity & Leakage Audit (`6,900` images):** `0` missing/corrupted images or masks, `0` `Thumbs.db`, `0` Classes 7–10, `0` exact/rotated/flipped duplicates, and `0` true near-duplicates across splits (`512 x 512` `MAE >= 13.33` across closest `32 x 32` cosine pairs).

## 7. Model Training, Augmentation, & Benchmark Results

### Methodology (`src/data/dataset.py`, `src/models/resnet50.py`, `src/training/train.py`)

- **Preprocessing & Augmentations (`DefectTransform`):** `224 x 224` bilinear resize (`RGB`), ImageNet normalization. For the expanded Classes 1–6 model (`6,900` prepared images), the `2,760` training images (`is_train=True`) received random H/V flips (`p=0.5`), lossless 90° orthogonal rotations (`{0°, 90°, 180°, 270°}`), and mild brightness/contrast jitter (`0.10/0.10`, `p=0.5`, image-only), keeping `(image, mask)` spatially aligned. The `690` validation and `3,450` test images (`is_train=False`) used strictly deterministic preprocessing without random augmentation. *(Note: the earlier Class 1-only baseline was trained prior to adding this expanded augmentation pipeline.)*
- **ResNet50 Transfer Learning:** `ResNet50_Weights.IMAGENET1K_V2` (`TORCH_HOME=.cache/torch`), `Dropout(0.3) -> Linear(2048, 1)` logit head, dynamic `BCEWithLogitsLoss(pos_weight=...)`, `batch_size=16`, `grad_accum_steps=2`, CUDA AMP FP16, `seed=42`.
- **Two-Stage Schedule:** 3-epoch head warmup (`lr=1e-3`) followed by `layer3`+`layer4`+`fc` fine-tuning (`backbone_lr=1e-4`, `head_lr=5e-4`, `CosineAnnealingLR`, early stopping `patience=6` on `val_loss`). Decision threshold tuned on `val.csv` (`0.01`–`0.99`, maximizing `F2`).

### Observed Benchmark Results (DAGM 2007 Proxy Benchmarks Only)

| Experiment | Split | Samples | Epoch / Threshold | Accuracy | Precision | Recall | F1 | F2 | FNR | Confusion Matrix `[[TN, FP], [FN, TP]]` |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Class 1 Baseline** | `val.csv` | 115 | Ep 20 / `0.50` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | `[[99, 0], [0, 16]]` |
| **Class 1 Baseline** | `test.csv` | 575 | Ep 20 / `0.50` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | `[[504, 0], [0, 71]]` |
| **Classes 1–6** | `dagm_1_6/val.csv` | 690 | Ep 10 / `0.50` | 0.9957 | 1.0000 | 0.9663 | 0.9829 | 0.9729 | 0.0337 | `[[601, 0], [3, 86]]` |
| **Classes 1–6** | `dagm_1_6/test.csv` | 3,450 | Ep 10 / `0.50` | 0.9959 | 0.9955 | 0.9736 | 0.9844 | 0.9779 | 0.0264 | `[[2994, 2], [12, 442]]` |

- **Per-Class Test Highlight (`Classes 1–6`):** `Class1` (`FNR=0.0000`), `Class4` (`FNR=0.0000`, `1` FP), and `Class6` (`FNR=0.0000`) achieved 100% recall; `Class2` and `Class3` each had `3` FNs (`FNR=0.0357`); **`Class5`** had `6` of the `12` false negatives and `1` FP on the held-out test set (`Recall=0.9250`, `FNR=0.0750`), and separately all `3` validation false negatives occurred in `Class5`.
- **Losses, Checkpoint, & Compute:** `best_val_loss=0.0964` (`Ep 10`, early stopping at `Ep 16`), `test_loss=0.0973`; `checkpoints/dagm_1_6/best_resnet50.pt` (SHA-256 `8E6C688C4A4636ED20A44B8D0FE091DBD5BDCB8EDDB2D31138C7CDD1A924C9A7`); RTX 4050 Laptop GPU (`6.0 GB` VRAM), training duration `666.43s` (peak VRAM `603.78 MB`), test inference `54.366s`.
- **Full Details:** See [docs/week1_final_report.md](docs/week1_final_report.md).

> **Important Scope Limitation:** These metrics are observed strictly on the synthetic grayscale **DAGM 2007** benchmark and **do not establish real-garment defect detection performance or production readiness** for Weave Perfect Apparel. Real garment inspection requires client-domain data collection, retraining, and validation on actual garment photography.

### Commands (WSL)

```bash
source .venv-wsl/bin/activate

# 1. Run all 19 unit & smoke tests (offline, no weight downloads)
python -m unittest discover -s tests -v

# 2. Prepare combined Classes 1-6 manifests (after archives are in data/raw/)
python -m src.data.prepare_dataset --classes 1 2 3 4 5 6 --processed-dir data/processed/dagm_1_6 --seed 42 --val-ratio 0.2

# 3. Train ResNet50 on combined Classes 1-6
export TORCH_HOME="$PWD/.cache/torch"
python -m src.training.train --train-manifest data/processed/dagm_1_6/train.csv --val-manifest data/processed/dagm_1_6/val.csv --checkpoint-dir checkpoints/dagm_1_6 --epochs 30 --patience 6 --seed 42

# 4. Evaluate on validation or held-out test split
python -m src.training.evaluate --checkpoint checkpoints/dagm_1_6/best_resnet50.pt --split val --manifest data/processed/dagm_1_6/val.csv
python -m src.training.evaluate --checkpoint checkpoints/dagm_1_6/best_resnet50.pt --split test --manifest data/processed/dagm_1_6/test.csv --output-json checkpoints/dagm_1_6/test_evaluation.json
```

## 8. Project Status

Week 1 (Checkpoint 1) engineering, pooled DAGM Classes 1–6 binary training/evaluation, leakage audit, and documentation ([docs/week1_final_report.md](docs/week1_final_report.md)) are complete. Real Weave Perfect Apparel client dataset onboarding and domain validation remain pending receipt of client garment images.
