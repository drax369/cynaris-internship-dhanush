# Weave Perfect Apparel — Garment Defect Detection

## 1. Project Overview

This project aims to develop an image classification system
that identifies defective and non-defective garments using
deep learning and computer vision.

## 2. Project Objectives

- Prepare and explore garment defect image datasets.
- Develop an image preprocessing pipeline.
- Train a baseline CNN classifier.
- Evaluate model performance using appropriate metrics.
- Reduce false negatives (defective garments classified as
  non-defective).

## 3. Technology Stack

- Python
- PyTorch
- Torchvision
- ResNet50
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

## 4. Project Structure

- data/: Raw and processed datasets.
- notebooks/: Data exploration and experiments.
- src/: Application source code.
- models/: Saved model artifacts.
- checkpoints/: Training checkpoints.
- tests/: Automated tests.
- docs/: Project documentation.

## 5. Environment Setup

Activate the WSL virtual environment:

    source .venv-wsl/bin/activate

Install dependencies:

    python -m pip install -r requirements.txt

## 6. Dataset

### Selected Proxy Dataset: DAGM 2007 (Class 1)

Because the official Weave Perfect Apparel client dataset has not yet been received, Phase 1 uses the public **DAGM 2007** weakly supervised textured surface defect benchmark (**Class 1**), stored locally at `data/raw/Class1.zip` and extracted to `data/raw/Class1/` (with Windows `Thumbs.db` files excluded).

- **Source**: DAGM 2007 Symposium (*Weakly Supervised Learning for Industrial Optical Inspection*, Class 1 synthetic textured surface dataset).
- **Image Properties**: Single-channel grayscale (`L` mode) `.PNG` images at `512 x 512` resolution, accompanied by `512 x 512` binary defect segmentation masks (`*_label.PNG`) for defective samples.
- **Original Archive Breakdown**:
  - **Official `Train`** (`Class1/Train`, IDs `0576`–`1150`): **575** images (**496** non-defective / `0`, **79** defective / `1`, **79** defect masks in `Train/Label/`).
  - **Official `Test`** (`Class1/Test`, IDs `0001`–`0575`): **575** images (**504** non-defective / `0`, **71** defective / `1`, **71** defect masks in `Test/Label/`). *(Total PNG files under `Class1/Test/` including masks = 646.)*
- **Preprocessing & Reproducible Splits** (`src/data/prepare_dataset.py`, `seed=42`):
  - Only the official `Train` set is split using a deterministic **stratified 80/20** split into `data/processed/train.csv` and `data/processed/val.csv`.
  - Official `Test` labels are exported separately to `data/processed/test.csv` and kept strictly isolated for final evaluation (never used for training or hyperparameter tuning).
  - For ResNet50 compatibility (`src/data/dataset.py`), grayscale images are converted to 3-channel RGB, resized to `224 x 224`, and normalized with ImageNet mean `(0.485, 0.456, 0.406)` and std `(0.229, 0.224, 0.225)` (with horizontal/vertical flips available for training).

| Manifest | Source Split | Total | Non-Defective (`0`) | Defective (`1`) | Defect Masks |
| --- | --- | ---: | ---: | ---: | ---: |
| `data/processed/train.csv` | `Train` (80%) | 460 | 397 (86.30%) | 63 (13.70%) | 63 |
| `data/processed/val.csv` | `Train` (20%) | 115 | 99 (86.09%) | 16 (13.91%) | 16 |
| `data/processed/test.csv` | `Test` (held-out) | 575 | 504 (87.65%) | 71 (12.35%) | 71 |

- **Limitations**:
  - DAGM 2007 Class 1 consists of synthetic grayscale texture patches (`512 x 512`), not real RGB garment photographs from Weave Perfect Apparel.
  - Strong class imbalance (~13.7% defective in `train.csv`, `pos_weight ≈ 6.30`) requires class-weighted loss or resampling and recall/FNR-focused evaluation rather than accuracy alone.

## 7. Model Training & Evaluation Methodology

### Training Pipeline (`src/training/train.py` & `src/models/resnet50.py`)

- **Model**: `ResNet50` with ImageNet pretrained weights (`ResNet50_Weights.IMAGENET1K_V2`), replacing the final `fc` layer with `Dropout(0.3) -> Linear(2048, 1)` for binary defect logits.
- **Pretrained Weight Caching**: `TORCH_HOME` defaults to `.cache/torch/` inside `project-01/` (git-ignored via `.cache/`).
- **Class Imbalance**: `BCEWithLogitsLoss(pos_weight=...)` where `pos_weight` is computed dynamically from `data/processed/train.csv` (`negatives / positives`).
- **Two-Stage Transfer Learning**:
  - **Epochs 1–3 (Warmup)**: Freeze backbone (`conv1`, `bn1`, `layer1`–`layer4`), train `fc` head only (`lr=1e-3`, `AdamW`, `weight_decay=1e-4`).
  - **Epochs 4–20 (Fine-Tuning)**: Unfreeze `layer3` and `layer4` alongside `fc` with differential learning rates (`backbone_lr=1e-4`, `head_lr=5e-4`) and `CosineAnnealingLR`. Frozen earlier BatchNorm layers stay in eval mode.
- **GPU & Memory Settings**: `224 x 224` RGB inputs, `batch_size=16`, `grad_accum_steps=2` (effective batch size `32`), CUDA mixed precision (`torch.amp`), and `seed=42`.
- **Model Selection & Threshold Tuning (`val.csv` only)**:
  - `checkpoints/best_resnet50.pt` is saved at the **lowest validation loss** with early stopping (`patience=6` after warmup).
  - After reloading the best checkpoint, probabilities on `data/processed/val.csv` are swept across `0.01`–`0.99` (step `0.01`) to choose the threshold maximizing **F2-score** (breaking ties by higher recall).
  - `data/processed/test.csv` is never loaded during training or threshold tuning.

### Reported Metrics & DAGM 2007 Class 1 Results

Both default (`0.50`) and tuned-threshold metrics are reported transparently:

- Accuracy
- Precision
- Recall
- F1-score
- F2-score
- False negative rate (FNR)
- Confusion matrix (`[[TN, FP], [FN, TP]]`)

#### Observed Benchmark Results (DAGM 2007 Class 1 Only)

- **Checkpoint**: `checkpoints/best_resnet50.pt` (Epoch `20`, `best_val_loss=0.0274`, `threshold=0.50`, `seed=42`, CUDA AMP on RTX 4050 Laptop GPU, peak VRAM `603.78 MB`, training duration `185.31s`).
- **Held-out Test Report**: Saved in `checkpoints/test_evaluation.json` (`test_loss=0.0297`, inference duration `12.458s` on `575` samples).

| Split | Samples | Threshold | Accuracy | Precision | Recall | F1 | F2 | FNR | Confusion Matrix `[[TN, FP], [FN, TP]]` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `val.csv` | 115 (99 neg, 16 pos) | 0.50 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | `[[99, 0], [0, 16]]` |
| `test.csv` | 575 (504 neg, 71 pos) | 0.50 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | `[[504, 0], [0, 71]]` |

> **Important Scope Limitation**: These metrics are observed strictly on the **DAGM 2007 Class 1** synthetic grayscale surface-texture benchmark and **do not establish real-garment defect detection performance** for Weave Perfect Apparel. Real garment inspection introduces fabric diversity, colors/prints, seams, folds, varied lighting, camera angles, and defect types absent from DAGM Class 1. Final client-domain validation requires real labeled Weave Perfect Apparel garment images.

### Commands (WSL)

```bash
source .venv-wsl/bin/activate

# 1. Run unit & smoke tests (no pretrained weight download)
python -m unittest discover -s tests -v

# 2. Train ResNet50 on train.csv / val.csv (downloads IMAGENET1K_V2 into .cache/torch/ on first run)
python -m src.training.train

# 3. Evaluate saved checkpoint on validation split
python -m src.training.evaluate --split val

# 4. Final held-out test evaluation (explicitly invoked only when ready)
python -m src.training.evaluate --split test --output-json checkpoints/test_evaluation.json
```

## 8. Project Status

Phase 1 (dataset preparation and validation) and Phase 2 (ResNet50 training on DAGM 2007 Class 1 `train.csv`/`val.csv` and held-out evaluation on `test.csv`) are complete. Model training and evaluation on real Weave Perfect Apparel garment data remain pending receipt of the client dataset.
