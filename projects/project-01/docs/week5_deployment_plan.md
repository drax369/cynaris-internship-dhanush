# Week 5 Deployment Plan & Model Handoff — Garment Defect Detection

**Project:** Weave Perfect Apparel — Garment Defect Detection
**Internship Organization / Client Project:** Cynaris Solutions AI/ML Internship (`projects/project-01/`)
**Milestone:** Week 5 — Deployment Plan + Model Handoff
**Current Status:** Benchmark prototype & training/evaluation pipeline completed on **DAGM 2007 Classes 1–6**. **Not production-ready**; production deployment, industrial camera integration, and automated daily retraining remain proposed future stages pending Weave Perfect Apparel garment data and pilot validation.

> [!IMPORTANT]
> **Implemented vs. Proposed Scope:** Sections 2, 3, and the repository artifact inventory in Section 10 document verified code, model weights, and benchmark metrics currently implemented in `projects/project-01/`. Sections 4–8 describe a **proposed** industrial architecture, QC SOP, maintenance lifecycle, and phased rollout plan; no physical camera has been purchased or installed, no production server/database has been deployed, and no automated retraining pipeline is active.

---

## 1. Executive Summary & Deployment Objectives

This document provides the **technical handoff specification** for the Week 3 recall-focused binary defect classifier and the **proposed end-to-end deployment blueprint** for transitioning from a synthetic benchmark prototype to an operator-supervised garment inspection system at Weave Perfect Apparel.

### Deployment Objectives
1. **High Defect Capture (Safety-First Recall):** Achieve and sustain the client target of **defective-class recall `>= 91.0%`** alongside **overall accuracy `>= 92.0%`** on real garment imagery, prioritizing minimization of missed defects (false negatives).
2. **Traceable, Integrity-Checked Model Handoff Specification:** Document reproducible PyTorch training/evaluation pipelines (`src/`), verified local reference checkpoints with SHA-256 digests (`checkpoints/week3_recall/best_week3_recall.pt`), and deterministic preprocessing (`DefectTransform`), while noting artifact size constraints blocking direct portal upload.
3. **Human-Supervised Operational Integration:** Ensure AI flags support Weave Perfect Apparel quality-control (QC) inspectors with full override logging and auditability—**never** auto-rejecting garments until a real-garment pilot passes formal client acceptance testing.
4. **Controlled Lifecycle Governance:** Establish dataset versioning, staging validation, rollback safeguards, and phased rollout gates before introducing client-domain retraining into production.

### Core Domain Caveat
The reference checkpoint (`checkpoints/week3_recall/best_week3_recall.pt`) was trained and evaluated **exclusively on the public DAGM 2007 synthetic surface-defect dataset (Classes 1–6)**, not on actual Weave Perfect Apparel fabric or garment photography. Benchmark numbers verify pipeline correctness and recall tuning mechanics on synthetic textures, **not** production garment inspection performance.

---

## 2. Current Model Specification (Implemented Handoff Baseline)

Model construction, checkpoint loading, deterministic preprocessing, and benchmark evaluation/inference are implemented and verified. The production camera-to-prediction service is not yet implemented.

| Specification Item | Verified Implementation Detail | Source |
| --- | --- | --- |
| **Task Formulation** | Binary image classification (`0 = non_defective`, `1 = defective`) | [`src/data/prepare_dataset.py`](../src/data/prepare_dataset.py) |
| **Architecture** | `torchvision.models.resnet50` backbone (`2048`-dim pooled features) + binary head `Dropout(p=0.3) -> Linear(2048, 1)` | [`src/models/resnet50.py`](../src/models/resnet50.py) |
| **Initialization Provenance** | Week 1 initialized with `ResNet50_Weights.IMAGENET1K_V2`, trained on DAGM 1–6 (`best_resnet50.pt`, Epoch 10); Week 3 resumed full state dict strictly (`layer3`, `layer4`, `fc` fine-tuned) | [`src/training/finetune.py`](../src/training/finetune.py) |
| **Input Format & Resize** | `224 x 224` 3-channel RGB (`BILINEAR` interpolation; grayscale sources converted to RGB in loader) | [`src/data/dataset.py`](../src/data/dataset.py) |
| **Normalization** | ImageNet `mean = (0.485, 0.456, 0.406)`, `std = (0.229, 0.224, 0.225)` | [`src/data/dataset.py`](../src/data/dataset.py) |
| **Inference Augmentation** | None (`is_train=False`: strictly deterministic resize + tensor conversion + normalization) | [`src/data/dataset.py`](../src/data/dataset.py) |
| **Model Output** | Single raw logit converted via `torch.sigmoid(logit)` to `defective` probability `p in [0, 1]` | [`src/training/train.py`](../src/training/train.py) |
| **Week 3 Checkpoint Path** | `checkpoints/week3_recall/best_week3_recall.pt` (`94,366,651` bytes, Best Epoch `3`) | `week3_test_evaluation.json` |
| **Checkpoint SHA-256** | `6756C6D2E4816B8A79A981A734CB4C11EDC94740CD5937AFA4BF055049D2CF15` | `week3_test_evaluation.json` |
| **Source Week 1 SHA-256** | `8E6C688C4A4636ED20A44B8D0FE091DBD5BDCB8EDDB2D31138C7CDD1A924C9A7` | `week3_experiment_config.json` |
| **Selected Threshold** | **`0.12`** (tuned exclusively on `val.csv` via `tune_threshold_recall_constrained` maximizing recall with `accuracy >= 0.92`) | `week3_validation_threshold_analysis.json` |
| **Loss Weighting Used** | `BCEWithLogitsLoss(pos_weight=6.731092)` (`base_pos_weight = 2403 / 357`, `pos_weight_multiplier = 1.0`) | `week3_experiment_config.json` |
| **Runtime Environment** | WSL2 `.venv-wsl` (`Python 3.12.3`, `torch==2.11.0+cu128`, `torchvision==0.26.0+cu128`, `Pillow`, `numpy`) | [`requirements.txt`](../requirements.txt) |

**Strict Checkpoint Loading Contract:** Production/staging loaders must use `load_checkpoint_into_classifier()` in [`src/models/resnet50.py`](../src/models/resnet50.py), which builds `resnet50(weights=None)`, loads `model_state_dict` with `strict=True`, checks binary head shapes `fc.1.weight (1, 2048)` and `fc.1.bias (1,)`, and verifies exact weight restoration + SHA-256 provenance before inference.

### Model Handoff Constraint & Weight Distribution
- **Portal Size Limit vs. Week 3 ResNet50 Reference Checkpoint:** The Week 3 ResNet50 checkpoint (`checkpoints/week3_recall/best_week3_recall.pt`) is `94,366,651` bytes (approximately **`94.4 MB`**, SHA-256 `6756C6D2E4816B8A79A981A734CB4C11EDC94740CD5937AFA4BF055049D2CF15`), which still **exceeds the `10 MB` internship portal upload limit**.
- **GitHub Repository Scope:** Model checkpoint directories (`checkpoints/`) are excluded by `.gitignore`, so the GitHub repository link covers source code, tests, manifests/documentation, and configuration—and does **not** necessarily contain any checkpoint weights.
- **Experimental Compact Candidate (`MobileNetV3-Small` Full FP32 Export):** As an exploratory sub-`10 MB` packaging check, a weights-only Full FP32 export of `MobileNetV3-Small` was created at `checkpoints/mobilenetv3_small/mobilenetv3_small_fp32_weights.pt` (**`6,202,637` bytes**, `~6.20 MB` / `5.92 MiB`, SHA-256 `03B94766D7BC74E3173CD74B4E9BF5EAD0483E18669CB39F571C6F5738E6A1EF`) with metadata in `checkpoints/mobilenetv3_small/mobilenetv3_small_fp32_metadata.json`. Strict `weights_only=True` loading and exact `0.0` logit/probability parity against `checkpoints/mobilenetv3_small/best_mobilenetv3_small.pt` were verified across all `690` records of `data/processed/dagm_1_6/val.csv` under CUDA AMP, pure CUDA FP32, and CPU FP32. However:
  - MobileNetV3-Small is an **experimental compact candidate**, **not** a replacement for the Week 3 ResNet50 reference model.
  - Its validation recall at the selected `0.28` threshold is **`84.27%`** under CUDA AMP (`80.90%` under pure FP32 on CPU or non-AMP CUDA)—**below the client's `91%` recall target**.
  - **No MobileNetV3 held-out test-set (`test.csv`) evaluation has been performed.**
- **Current Delivery Status:** Because `checkpoints/` is excluded from Git and the `~94.4 MB` ResNet50 checkpoint exceeds the `10 MB` portal cap, the Week 3 ResNet50 reference weights have **not** been delivered via the portal or guaranteed in the GitHub link. Both the Week 3 ResNet50 reference checkpoint and the experimental MobileNetV3-Small FP32 weights are verified locally only.

---

## 3. Benchmark Performance (DAGM 2007 Classes 1–6)

Results below are measured on the **project's held-out DAGM 2007 test split** (`data/processed/dagm_1_6/test.csv`: `3,450` images = `2,996` non-defective + `454` defective across Classes 1–6), evaluated once using `checkpoints/week3_recall/best_week3_recall.pt` on `cuda` (`58.76s` total evaluation time including DataLoader I/O). Threshold `0.12` was selected strictly from `val.csv` (`690` images) and never tuned on test data.

### Held-Out Test Comparison: Threshold `0.12` vs. Threshold `0.50`

| Operating Point | Accuracy | Precision | Defective Recall | F1 | F2 | FNR | Confusion Matrix `[[TN, FP], [FN, TP]]` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Selected Threshold `0.12` (Val-Tuned)** | **94.12%** (`0.9412`) | **69.46%** (`0.6946`) | **98.68%** (`0.9868`) | `0.8153` | `0.9102` | `1.32%` | **`[[2799, 197], [6, 448]]`** |
| **Default Threshold `0.50` (Reference)** | **99.48%** (`0.9948`) | **98.23%** (`0.9823`) | **97.80%** (`0.9780`) | `0.9801` | `0.9788` | `2.20%` | **`[[2988, 8], [10, 444]]`** |

*(Reference Week 3 validation metrics on `val.csv` (`n = 690`): `@ 0.12` -> `93.48%` accuracy, `66.67%` precision, `98.88%` recall, `[[557, 44], [1, 88]]`; `@ 0.50` -> `99.42%` accuracy, `100.00%` precision, `95.51%` recall, `[[601, 0], [4, 85]]`. Prior Week 1 baseline `@ 0.50` on `test.csv`: `99.59%` accuracy, `99.55%` precision, `97.36%` recall, `[[2994, 2], [12, 442]]`.)*

### False-Positive vs. False-Negative Trade-Off Analysis
- **Recall Gain vs. False-Alarm Cost:** Lowering the threshold from `0.50` to `0.12` reduced held-out test false negatives from **`10` to `6`** (recovering `4` additional defective patches: `Class2_0120`, `Class3_0178`, `Class5_0043`, `Class5_0102`), raising recall to **`98.68%`**. However, catching those `4` defects added **`189` false positives** (`FP` rose from `8` to `197`), dropping aggregate precision by **28.77 percentage points** (`98.23% -> 69.46%`).
- **Class-Specific Concentration (`Class5` Warning):** In the DAGM benchmark at `0.12`, **`196` of `197` (`99.49%`)** test false positives occurred in `Class5` (`39.60%` false-positive rate on `495` clean `Class5` images; `28.73%` `Class5` precision), while Classes `2, 3, 4, 6` had `0` false positives and `Class1` had `1`. At `0.50`, both client benchmark thresholds (`99.48% >= 92%` accuracy, `97.80% >= 91%` recall) were already met with only `8` false positives (all in `Class5`).
- **Operational Takeaway for Deployment:** A single aggressive low threshold (`0.12`) across heterogeneous textile patterns can overload human reviewers on complex weaves without class-specific calibration or higher-resolution retraining, underscoring why **threshold calibration on client garments** and **human-in-the-loop review** are mandatory before live enforcement.

---

## 4. Camera & Image Acquisition Specifications *(Proposed — Hardware Not Purchased or Installed)*

No industrial camera, lens, or lighting rig has been selected, purchased, or installed yet. The specifications below define a **provisional industrial baseline** for Pilot Phase 1 engineering evaluation:

| Subsystem | Provisional Recommendation | Engineering Rationale |
| --- | --- | --- |
| **Sensor Shutter** | **Global Shutter** CMOS | Eliminates rolling-shutter geometric skew/shearing on moving conveyor belts or indexed inspection tables. |
| **Color vs. Monochrome** | **Color (RGB)** Industrial Area-Scan (GigE Vision / USB3 Vision) | Although DAGM 2007 is grayscale, real Weave Perfect Apparel garments require detecting dye stains, color bleeding, oil spots, shade shifts, and print defects alongside structural flaws (holes, slubs, dropped stitches). |
| **Provisional Resolution** | **~2 MP to 5 MP** (e.g., `1920 x 1200` to `2448 x 2048`, uncompressed `.png` / raw SDK buffer) | Provides headroom for cropping or higher-resolution model upgrades (`384 x 384` / `512 x 512`) and avoids `224 x 224` blur on small textile defects; exact pixel count is **provisional** pending defect/FOV measurement. |
| **Frame Rate & Triggering** | **Hardware-triggered** (photoelectric / optical / encoder PLC trigger), `>= 15–30 fps` burst capability | Synchronizes capture cleanly per garment station or conveyor step, avoiding motion blur and duplicate frames of stationary garments. |
| **Exposure Time** | Short fixed manual exposure (target **`<= 0.5–2.0 ms`** under high-output LED lighting; auto-exposure disabled) | Designed to limit motion blur under the assumed operating conditions; actual exposure requirements must be calculated and verified during the camera pilot. Maintains consistent brightness expected by `ImageNet` normalization. |
| **Optics / Lens** | Low-distortion **fixed focal length C-mount** machine-vision lens (locked focus & iris screws) | Prevents perspective warp and focal drift across shifts; focal length selected after measuring working distance and FOV. |
| **Mounting & Working Distance** | Rigid vibration-isolated overhead frame, perpendicular (`90°`) to fabric plane; working distance sized to cover full garment inspection zone (`~0.6–1.2 m` provisional) | Prevents vibration blur, keystone distortion, and scale variation between batches. |
| **Illumination** | High-CRI **diffuse dome, flat-field, or dual-angle bar LED lighting** (constant-current DC controller; optional cross-polarization for shiny synthetics) | Suppresses ambient factory flicker (`50/60 Hz`), hard shadows from garment seams/folds, and specular glare; angled side lighting may be evaluated during pilot for subtle surface relief flaws. |

### Required Measurements Before Final Camera/Lens Procurement
Final resolution and focal-length selection **cannot** be finalized until Weave Perfect Apparel supplies or measures on-site:
1. **Smallest defect dimension (`mm`):** Minimum flaw size required to detect (targeting **`>= 3–5` pixels** across the smallest defect width: `required_px_width = (FOV_width_mm / min_defect_mm) * pixels_per_defect`).
2. **Garment dimensions & Field of View (`FOV`):** Full garment vs. panel-by-panel zoning (`multi-camera` vs. single wide FOV).
3. **Conveyor / table speed (`m/min`) and garment cycle rate (`garments/min`):** Determines maximum exposure time (`blur < 0.5 px`) and minimum camera trigger rate.

---

## 5. Inference Pipeline Architecture *(Proposed Production Design)*

### End-to-End Architecture

```text
+--------------------+     +--------------------+     +--------------------------+
|  Industrial Camera | --> |   Image Capture    | --> |   Image Quality Checks   |
| (Hardware Trigger) |     | (SDK / Ring Buffer)|     | (Corrupt/Blur/Exposure)  |
+--------------------+     +--------------------+     +--------------------------+
                                                                    |
                     +----------------------------------------------+
                     | Pass QC Checks               | Fail QC Checks (Blur/Dark/Corrupt)
                     v                              v
+----------------------------------+     +----------------------------------------+
|   Deterministic Preprocessing    |     | Route to "Retake / Manual Check" Queue |
| (RGB, 224x224 BILINEAR,          |     | & Log Acquisition Alert                |
|  ImageNet Mean/Std, No Aug)      |     +----------------------------------------+
+----------------------------------+
                     |
                     v
+----------------------------------+
|   ResNet50 Inference Engine      |
| (Pinned Checkpoint + SHA-256,    |
|  AMP FP16 GPU or CPU Fallback)   |
+----------------------------------+
                     |
                     v
+----------------------------------+     +----------------------------------------+
|    Threshold Decision Logic      | --> |          QC Operator Review            |
| (p >= thr -> Flagged / Review;   |     | (Approve / Confirm Defect / Override + |
|  Untested Triage Bands Optional) |     |  Reason Code — No Auto-Reject in Pilot)|
+----------------------------------+     +----------------------------------------+
                                                            |
                                                            v
                                         +----------------------------------------+
                                         |      Database & Immutable Logging      |
                                         | (PostgreSQL / Time-Series + Image Blob |
                                         |  Store: SKU, Lot, p, SHA-256, Latency) |
                                         +----------------------------------------+
```

### Architecture Design & Engineering Considerations
- **Implemented vs. Missing Pieces:** Deterministic preprocessing (`build_transforms(image_size=224, is_train=False)`), strict checkpoint loading (`load_checkpoint_into_classifier()`), and sigmoid probability inference are implemented in `src/`. The capture service, pre-inference image quality gate, operator UI, and database logger are **not yet built**.
- **Reference Model vs. Experimental Compact Candidate:** `ResNet50` remains the proposed Week 3 reference deployment architecture shown above. Separately, `MobileNetV3-Small` ([`src/models/mobilenetv3.py`](../src/models/mobilenetv3.py), [`src/training/train_mobilenetv3.py`](../src/training/train_mobilenetv3.py)) is implemented as an **alternative compact candidate under evaluation** (`6,202,637`-byte Full FP32 weights-only export); it has only been parity-checked on `val.csv` (`84.27%` CUDA AMP recall, below the `91%` target, with no `test.csv` evaluation) and does not replace ResNet50. Neither model is deployed in production.
- **Pre-Inference Quality Checks:** Reject or flag unreadable/corrupted buffers, clipped exposure (`% saturated/underexposed pixels`), severe motion blur (e.g., Laplacian variance below threshold), or empty/misframed conveyor shots so bad frames do not produce silent false negatives.
- **CPU vs. GPU Inference & Batching:**
  - *Observed baseline:* Evaluated `3,450` images in `58.76s` (`~17.03 ms/image` including DataLoader I/O, `batch_size=16`, `cuda` AMP on an `RTX 4050` Laptop GPU, `~603 MB` peak VRAM during fine-tuning/eval).
  - *Production sizing:* Inline single-garment triggers use **`batch_size=1`** for deterministic per-item latency; multi-camera stations can use tiny micro-batches (e.g., `4` views simultaneously) to maximize GPU utilization. GPU inference (`CUDA` FP16, or future `ONNX Runtime`/`TorchScript` export) can aim for a **proposed sub-50 ms end-to-end latency target**, while CPU inference remains a lower-throughput fallback for offline audit or backup mode. Neither hardware path has been benchmarked in live production; formal end-to-end latency benchmarking (`p50`, `p95`, `p99` from image capture through preprocessing, inference, and database logging) on the **final deployment hardware** is required during the pilot.
- **Model & Config Versioning:** Every prediction record must log `model_version`, `checkpoint_filename`, exact **`checkpoint_sha256`**, `threshold_used`, `image_size`, preprocessing version, and `git_commit`. Startup must verify `compute_file_sha256(checkpoint_path)` against a pinned manifest and refuse to serve on mismatch.
- **Error Handling & Fail-Safe Mode:** On camera disconnect, corrupt frame, timeout, or CUDA OOM/runtime exception, log a structured alert, halt automated scoring for that garment, and route the item directly to manual human QC inspection (**fail-safe to human review, never silent pass**).

---

## 6. Quality-Control Operations *(Proposed SOP)*

1. **Human Review for All Flagged Garments:** Every garment flagged at or above the active recall threshold is inspected by a Weave Perfect Apparel QC operator via a station monitor highlighting the captured image and predicted defect probability.
2. **No Automatic Rejection Prior to Pilot Validation:** During initial deployment phases, the system operates in advisory/assisted inspection mode only. Automated diverters/reject gates remain **disabled** until real-garment pilot accuracy, recall, precision, and false-alarm rates pass formal client acceptance criteria.
3. **Manual Override & Audit Trail:** Operators must record an explicit disposition (`Confirmed Defective` with defect category, or `False Positive Override` with reason code such as fold/seam/print pattern). Every decision writes an immutable audit record (`timestamp`, `operator_id`, `garment_id`, `fabric_sku`, `model_prob`, `threshold`, `checkpoint_sha256`, `final_disposition`).
4. **Escalation for Uncertain Predictions *(Untested Hypothesis)*:** While threshold `0.50` gave `99.48%` accuracy / `98.23%` precision / `97.80%` recall on DAGM test data and `0.12` gave `94.12%` accuracy / `69.46%` precision / `98.68%` recall, a future pilot *could* test a two-threshold escalation workflow:
   - `p >= 0.50`: High-confidence defect flag -> priority QC verification.
   - `0.12 <= p < 0.50`: Uncertain / escalated secondary review queue.
   - `p < 0.12`: Passed (subject to random QC sampling).
   *(This triage scheme is an **untested operational hypothesis**, not a validated recommendation; no operator study or inspection-cost measurement exists yet.)*
5. **Daily Monitoring & False-Negative Audits:** Track daily alert rate, override/false-positive rate per fabric SKU, QC-check failure rate, and inference latency (`p95`/`p99`). Sample a fixed percentage (e.g., `5%–10%`) of passed (`< threshold`) garments for secondary manual QC audit to detect real-world **false negatives** and lighting/fabric drift early.

---

## 7. Daily Retraining & Model Maintenance Lifecycle *(Proposed — Not Yet Implemented)*

> [!NOTE]
> Automated or daily retraining is **not implemented** in `projects/project-01/`. Currently, training (`src/training/train.py`, `src/training/finetune.py`) and evaluation are executed manually offline via CLI.

Once live data collection begins, model maintenance should follow a gated **staging-first MLOps lifecycle** rather than blindly fine-tuning on unverified daily frames:

1. **Collect Production Images:** Archive raw captures alongside QC dispositions, uncertain-band escalations, false-positive overrides, and audited false negatives (missed defects).
2. **Label & Peer-Review Samples:** Trained QC leads review and confirm ground-truth binary labels (`0`/`1`) and fabric/defect tags, filtering misframed or blurry frames.
3. **Version Datasets & Prevent Leakage:** Materialize immutable, checksummed manifest snapshots (extending `src/data/prepare_dataset.py` + duplicate/near-duplicate leakage checks across splits by garment/lot ID so the same physical garment never spans train and validation/holdout).
4. **Retrain in Separate Staging Environment:** Run training/fine-tuning on an offline training workstation/GPU server (`stage` environment), completely isolated from the line inference process.
5. **Validate on a Fixed Golden Holdout Set:** Evaluate candidate weights on a locked, client-verified holdout benchmark (representing all target fabrics and defect modes) that is **never** used for training or threshold fitting.
6. **Compare Full Metric Suite:** Compare candidate vs. incumbent production model on **recall, precision, accuracy, FNR, aggregate confusion matrix, and per-fabric/per-category confusion matrices** (preventing improvements on one fabric from hiding precision collapse like DAGM `Class5`).
7. **Approval Gate Before Deployment:** Promote a new checkpoint + threshold bundle **only** after dual sign-off (ML engineering review + Weave Perfect Apparel QA lead approval) and brief shadow validation if architecture/threshold shifted substantially.
8. **Rollback Procedure *(Proposed Target)*:** Retain the previous production checkpoint (`SHA-256`), threshold config, and preprocessing version in versioned storage with a **proposed operational target of rolling back in under one minute** if field override rates, latency, or FNR degrade; this rollback procedure and recovery time must be **tested in staging and pilot drills** before production rollout.

---

## 8. Phased Deployment Roadmap

| Phase | Goal | Entry Gate | Exit / Acceptance Gate |
| --- | --- | --- | --- |
| **Phase 1: Hardware & Camera Pilot** | Measure defect sizes, FOV, speed, lighting glare; test provisional camera/lighting on sample client fabrics. | Facility measurement & bench space | Sharp, repeatable sample captures across dark/light/patterned fabrics; finalized optical BOM. |
| **Phase 2: Client-Domain Data Collection** | Capture and double-review labeled real Weave Perfect Apparel garments (`non_defective` + real defects). | Camera rig installed in pilot booth | Stratified `train`/`val`/`test` manifests verified leakage-free; sufficient defect coverage across SKUs. |
| **Phase 3: Domain Fine-Tuning & Calibration** | Retrain/fine-tune ResNet50 (and test `384`/`512` resolution if needed) on real garments; tune threshold on client `val`. | Clean labeled client dataset | Held-out client test satisfies `Accuracy >= 92%`, `Recall >= 91%`, and acceptable per-fabric FP burden. |
| **Phase 4: Shadow Deployment** | Run capture + inference silently alongside existing manual QC; log latency, uptime, and predictions without showing line stops. | Approved client-trained model | Zero crashes, target SLA latency met, stable quality-check pass rate over multi-day run. |
| **Phase 5: Human-Supervised Pilot** | Display AI flags/escalations to QC operators; capture manual overrides and conduct FN sampling audits. | Shadow run sign-off | Verified operator workflow, confirmed FNR/FPR targets in live operations, audited logging completeness. |
| **Phase 6: Production Rollout** | Formal production acceptance testing (UAT) and multi-station rollout under daily monitoring & gated staging maintenance. | Signed client UAT & rollback drill | Full operational handoff, SOP training complete, scheduled weekly/daily metric reviews. |

---

## 9. Risks, Limitations, Assumptions & Pending Client Inputs

### Known Technical Limitations & Risks
- **Synthetic-to-Real Domain Gap:** DAGM 2007 Classes 1–6 are grayscale `512 x 512` synthetic textures. Real apparel introduces colored yarns, prints, logos, folds, seams, buttons, wrinkles, and camera noise not seen during training.
- **High False-Positive Burden on Complex Textures at `0.12`:** On DAGM `Class5`, threshold `0.12` produced `39.60%` false positives (`196 / 495`) and `28.73%` precision. While this does **not** directly predict real garment scrap rates, it proves a single low global threshold can severely over-flag subtle backgrounds without per-fabric calibration or higher input resolution.
- **`224 x 224` Downsampling Risk:** Downsampling high-resolution captures (`512 x 512` in DAGM, likely `>= 1024 px` on industrial cameras) to `224 x 224` reduces pixel area substantially and may attenuate pinhole, broken-stitch, or micro-snag defects.
- **Missing Production Infrastructure:** Inference API/capture daemon, image quality checks, QC review UI, audit database, and staging retraining pipeline are design specifications not yet coded.

### Key Operational Assumptions
- Controlled indoor overhead LED lighting will replace variable ambient factory light at the inspection zone.
- Garments are presented flattened or predictably oriented inside the calibrated camera FOV during capture.
- A dedicated edge/workstation GPU (or benchmarked CPU host meeting line cycle time) will run inference locally without relying on external internet connectivity.

### Pending Client Inputs Required from Weave Perfect Apparel
1. Representative set of **labeled real garment images** (normal + every target defect category across fabric colors/weaves).
2. Physical inspection requirements: **minimum target defect size (`mm`)**, garment dimensions, and required **FOV**.
3. Production line throughput: **conveyor/table speed**, cycle time (`seconds/garment`), and maximum allowed inference latency.
4. Business cost tolerance for **false negatives vs. false positives** (to calibrate operating/triage thresholds with client QA).
5. Target deployment hardware spec (industrial PC / GPU model, OS, local storage/database preference, and network/MES integration requirements).

---

## 10. Handoff Checklist & Conclusion

### Artifact & Readiness Handoff Checklist

| Deliverable / Capability | Status | Location / Verification Evidence |
| --- | --- | --- |
| Reproducible DAGM 1–6 dataset prep & leakage-free manifests | **Implemented** | [`src/data/prepare_dataset.py`](../src/data/prepare_dataset.py), `data/processed/dagm_1_6/{train,val,test}.csv` |
| Deterministic eval & joint image/mask train transforms | **Implemented** | [`src/data/dataset.py`](../src/data/dataset.py) |
| ResNet50 classifier & strict full-checkpoint loader | **Implemented** | [`src/models/resnet50.py`](../src/models/resnet50.py) |
| Week 1 baseline (`dagm_1_6`) training & evaluation | **Implemented** | `checkpoints/dagm_1_6/best_resnet50.pt`, [`docs/week1_final_report.md`](week1_final_report.md) |
| Week 3 recall-focused fine-tuning & val-constrained selection | **Implemented** | [`src/training/finetune.py`](../src/training/finetune.py), [`src/training/metrics.py`](../src/training/metrics.py) |
| Verified Week 3 reference checkpoint & held-out evaluation artifacts | **Verified Locally (Weights Not Delivered via Portal/Git)** | `checkpoints/week3_recall/best_week3_recall.pt` (`94,366,651` bytes / `~94.4 MB`, SHA-256 `6756C6D2E4816B8A79A981A734CB4C11EDC94740CD5937AFA4BF055049D2CF15`), `week3_test_evaluation.json` (historical held-out DAGM `test.csv` evaluation on ResNet50; checkpoint exceeds `10 MB` portal limit) |
| Experimental MobileNetV3-Small training & Full FP32 compact export | **Implemented & Verified Locally — Experimental Candidate (Not Delivered via Portal/Git; No Test Evaluation)** | [`src/models/mobilenetv3.py`](../src/models/mobilenetv3.py), [`src/training/train_mobilenetv3.py`](../src/training/train_mobilenetv3.py), `checkpoints/mobilenetv3_small/mobilenetv3_small_fp32_weights.pt` (`6,202,637` bytes, SHA-256 `03B94766D7BC74E3173CD74B4E9BF5EAD0483E18669CB39F571C6F5738E6A1EF`), `mobilenetv3_small_fp32_metadata.json` (validation-only `val.csv` parity audit completed; `84.27%` CUDA AMP recall `< 91%` target; `test.csv` not evaluated) |
| Automated unit & regression tests (`37 passed`) | **Implemented & Passing** | `tests/` (`test_dataset.py`, `test_augmentations.py`, `test_multiclass.py`, `test_training.py`, `test_week3_finetune.py`, `test_mobilenetv3.py`) via `.venv-wsl/bin/python -m pytest -q` |
| Week 3 benchmark report & Week 5 deployment/handoff plan | **Implemented** | [`docs/week3_final_report.md`](week3_final_report.md), [`docs/week5_deployment_plan.md`](week5_deployment_plan.md) |
| Industrial camera rig, lighting, and PLC triggering | **Pending Client Pilot** | Provisional spec in Section 4; requires on-site measurements |
| Real-garment data onboarding & domain fine-tuning | **Pending Client Data** | Phases 2–3 in Section 8; mandatory prior to production |
| Live capture/inference daemon, QC UI, audit DB, daily MLOps | **Proposed Future Build** | Designs in Sections 5–7; not yet implemented |

### Conclusion
The `projects/project-01/` codebase provides a clean, verified, SHA-256-tracked ResNet50 binary defect-detection baseline and recall-oriented fine-tuning workflow evaluated on DAGM 2007 Classes 1–6 (`98.68%` held-out test recall and `94.12%` accuracy at the validation-selected `0.12` threshold, alongside `99.48%` accuracy / `98.23%` precision / `97.80%` recall at `0.50`). In addition, a smaller experimental `MobileNetV3-Small` Full FP32 weights-only export (`checkpoints/mobilenetv3_small/mobilenetv3_small_fp32_weights.pt`, `6,202,637` bytes, `< 10 MB`) has been locally verified for strict loading and validation parity on `val.csv`, though its `84.27%` CUDA AMP validation recall does **not** yet meet the client's `91%` recall target and no MobileNetV3 test-set evaluation has been performed. Because DAGM 2007 is a synthetic benchmark and ResNet50 threshold `0.12` exhibited high false positives on `Class5`—and neither model establishes real-garment accuracy or production readiness—the immediate path forward is hardware measurement (Phase 1), labeled client garment collection (Phase 2), client-domain retraining and threshold calibration (Phase 3), and human-supervised shadow/pilot trials (Phases 4–5) prior to any automated line rollout.
