"""Self-contained MobileNetV3-Small training, export, and held-out evaluation workflow."""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.dataset import (
    DAGMDefectDataset,
    IMAGENET_MEAN,
    IMAGENET_STD,
    build_transforms,
)
from src.data.prepare_dataset import ALLOWED_DAGM_CLASSES, PROJECT_ROOT
from src.models.mobilenetv3 import (
    DEFAULT_MOBILENET_CHECKPOINT,
    DEFAULT_MOBILENET_FP16_META,
    DEFAULT_MOBILENET_FP16_WEIGHTS,
    DEFAULT_MOBILENET_FP32_META,
    DEFAULT_MOBILENET_FP32_WEIGHTS,
    DEFAULT_MOBILENET_OUTPUT_DIR,
    DEFAULT_MOBILENET_SELECTIVE_META,
    DEFAULT_MOBILENET_SELECTIVE_WEIGHTS,
    MOBILENET_ARCH,
    assert_safe_mobilenet_output_dir,
    build_mobilenetv3_small_classifier,
    export_mobilenet_fp16,
    export_mobilenet_fp32,
    export_mobilenet_selective_fp32,
    freeze_mobilenet_backbone,
    get_mobilenet_parameter_groups,
    load_mobilenet_checkpoint,
    unfreeze_mobilenet_tail,
)
from src.models.resnet50 import DEFAULT_TORCH_HOME, compute_file_sha256, configure_torch_home
from src.training.metrics import (
    analyze_false_negatives,
    compute_binary_metrics,
    compute_per_class_metrics,
    format_metrics_report,
    format_per_class_report,
    tune_threshold_recall_constrained,
)
from src.training.train import evaluate_loader, set_seed, train_one_epoch

MOBILENET_CHECKPOINT_NAME = "best_mobilenetv3_small.pt"
MOBILENET_HISTORY_NAME = "training_history.json"
MOBILENET_THRESHOLD_ANALYSIS_NAME = "validation_threshold_analysis.json"
MOBILENET_CONFIG_NAME = "experiment_config.json"
MOBILENET_TEST_EVAL_NAME = "test_evaluation.json"


def _is_protected_test_manifest(manifest_path: str | Path) -> bool:
    path = Path(manifest_path)
    return path.name.lower() == "test.csv" or "test" in {
        part.lower() for part in path.stem.split("_")
    }


def _resolve_manifest_asset_path(raw_path: str | Path, project_root: Path) -> Path:
    """Resolve an image or mask path consistently against ``project_root``."""
    path = Path(str(raw_path))
    if not path.is_absolute():
        path = project_root / path
    return path.resolve()


def _build_preprocessing_metadata(image_size: int) -> dict[str, object]:
    """Return explicit deterministic preprocessing parameters for inference reproducibility."""
    return {
        "input_size": [int(image_size), int(image_size)],
        "color_mode": "RGB",
        "interpolation": "BILINEAR",
        "normalization": {
            "mean": list(IMAGENET_MEAN),
            "std": list(IMAGENET_STD),
        },
    }


def _seed_dataloader_worker(worker_id: int) -> None:
    """Deterministically seed Python, NumPy, and PyTorch RNGs inside DataLoader workers."""
    del worker_id
    worker_seed = torch.initial_seed() % (2 ** 32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)


@dataclass
class MobileNetV3TrainConfig:
    """Configuration for MobileNetV3-Small training on train.csv and val.csv only."""

    project_root: Path = PROJECT_ROOT
    train_manifest: Path = PROJECT_ROOT / "data" / "processed" / "dagm_1_6" / "train.csv"
    val_manifest: Path = PROJECT_ROOT / "data" / "processed" / "dagm_1_6" / "val.csv"
    output_dir: Path = DEFAULT_MOBILENET_OUTPUT_DIR
    torch_home: Path = DEFAULT_TORCH_HOME
    image_size: int = 224
    batch_size: int = 16
    grad_accum_steps: int = 2
    epochs: int = 24
    warmup_epochs: int = 4
    finetune_tail: bool = True
    unfreeze_from_block: int = 9
    warmup_lr: float = 1e-3
    backbone_lr: float = 1e-4
    head_lr: float = 5e-4
    weight_decay: float = 1e-4
    dropout: float = 0.2
    patience: int = 6
    min_val_accuracy: float = 0.92
    target_recall: float = 0.91
    seed: int = 42
    num_workers: int = 2
    use_amp: bool = True
    pretrained: bool = True
    weights_path: Path | None = None
    deterministic: bool = True
    device: str | None = None

    def __post_init__(self) -> None:
        self.project_root = Path(self.project_root)
        self.train_manifest = Path(self.train_manifest)
        self.val_manifest = Path(self.val_manifest)
        self.output_dir = Path(self.output_dir)
        self.torch_home = Path(self.torch_home)
        if self.weights_path is not None:
            self.weights_path = Path(self.weights_path)

        if _is_protected_test_manifest(self.train_manifest):
            raise ValueError(
                f"Training configuration cannot point train_manifest to test manifest: {self.train_manifest}"
            )
        if _is_protected_test_manifest(self.val_manifest):
            raise ValueError(
                f"Training configuration cannot point val_manifest to test manifest: {self.val_manifest}"
            )
        if self.train_manifest.resolve() == self.val_manifest.resolve():
            raise ValueError(
                "train_manifest and val_manifest must point to distinct manifest files."
            )
        assert_safe_mobilenet_output_dir(self.output_dir, project_root=self.project_root)


def validate_mobilenet_manifests(
    train_dataset: DAGMDefectDataset,
    val_dataset: DAGMDefectDataset,
    train_manifest: str | Path,
    val_manifest: str | Path,
) -> None:
    """Reject test records, disallowed classes, and train/val sample or path leakage."""
    allowed = {f"Class{c}" for c in ALLOWED_DAGM_CLASSES}
    for path, ds, split_role in (
        (Path(train_manifest), train_dataset, "train"),
        (Path(val_manifest), val_dataset, "val"),
    ):
        if _is_protected_test_manifest(path):
            raise ValueError(
                f"MobileNetV3 training/validation must never load test manifest ({path})."
            )
        sources = {str(r["source_split"]) for r in ds.records}
        if "Test" in sources:
            raise ValueError(
                f"{split_role} manifest contains official Test records: {sources}"
            )
        bad_classes = {c for c in ds.dagm_classes if c and c not in allowed}
        if bad_classes:
            raise ValueError(
                f"{split_role} manifest contains disallowed DAGM classes: {sorted(bad_classes)}"
            )

    train_ids = {str(r["sample_id"]) for r in train_dataset.records if r.get("sample_id")}
    val_ids = {str(r["sample_id"]) for r in val_dataset.records if r.get("sample_id")}
    overlap_ids = train_ids & val_ids
    if overlap_ids:
        raise ValueError(
            f"Train/validation leakage detected: overlapping sample_ids ({sorted(overlap_ids)[:5]})"
        )

    train_paths = {
        _resolve_manifest_asset_path(r["image_path"], train_dataset.project_root)
        for r in train_dataset.records
    }
    val_paths = {
        _resolve_manifest_asset_path(r["image_path"], val_dataset.project_root)
        for r in val_dataset.records
    }
    overlap_paths = train_paths & val_paths
    if overlap_paths:
        raise ValueError(
            "Train/validation leakage detected: overlapping image_paths "
            f"({[str(p) for p in sorted(overlap_paths)[:5]]})"
        )

    train_masks = {
        _resolve_manifest_asset_path(r["mask_path"], train_dataset.project_root)
        for r in train_dataset.records
        if str(r.get("mask_path", "")).strip()
    }
    val_masks = {
        _resolve_manifest_asset_path(r["mask_path"], val_dataset.project_root)
        for r in val_dataset.records
        if str(r.get("mask_path", "")).strip()
    }
    overlap_masks = train_masks & val_masks
    if overlap_masks:
        raise ValueError(
            "Train/validation leakage detected: overlapping mask_paths "
            f"({[str(p) for p in sorted(overlap_masks)[:5]]})"
        )


def _serializable_config(config: MobileNetV3TrainConfig) -> dict[str, object]:
    raw = asdict(config)
    return {
        k: (str(v) if isinstance(v, Path) else v)
        for k, v in raw.items()
    }


def _selection_rank(
    tuning_result: dict[str, object],
    val_loss: float,
) -> tuple[int, float, float, float, float]:
    """Rank epochs by validation constraint, recall, precision, accuracy, and -val_loss."""
    m = tuning_result["best_metrics"]
    return (
        1 if tuning_result["constraint_satisfied"] else 0,
        round(float(m["recall"]), 12),
        round(float(m["precision"]), 12),
        round(float(m["accuracy"]), 12),
        -round(float(val_loss), 12),
    )


def run_mobilenet_training(config: MobileNetV3TrainConfig) -> dict[str, object]:
    """Train MobileNetV3-Small using only train.csv and val.csv."""
    if config.epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {config.epochs}")

    output_dir = assert_safe_mobilenet_output_dir(
        config.output_dir, project_root=config.project_root
    )
    set_seed(config.seed, deterministic=config.deterministic)
    if config.pretrained and config.weights_path is None:
        configure_torch_home(config.torch_home)

    device = (
        torch.device(config.device)
        if config.device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    amp_enabled = bool(config.use_amp and device.type == "cuda")
    pin_memory = device.type == "cuda"

    train_dataset = DAGMDefectDataset(
        manifest_path=config.train_manifest,
        project_root=config.project_root,
        transform=build_transforms(image_size=config.image_size, is_train=True),
    )
    val_dataset = DAGMDefectDataset(
        manifest_path=config.val_manifest,
        project_root=config.project_root,
        transform=build_transforms(image_size=config.image_size, is_train=False),
    )
    validate_mobilenet_manifests(
        train_dataset, val_dataset, config.train_manifest, config.val_manifest
    )

    loader_generator = torch.Generator()
    loader_generator.manual_seed(config.seed)
    worker_init = _seed_dataloader_worker if config.num_workers > 0 else None

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=pin_memory,
        generator=loader_generator,
        worker_init_fn=worker_init,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=pin_memory,
        worker_init_fn=worker_init,
    )
    preprocessing_meta = _build_preprocessing_metadata(config.image_size)

    pos_weight_val = train_dataset.compute_pos_weight()
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight_val], dtype=torch.float32, device=device)
    )

    model = build_mobilenetv3_small_classifier(
        pretrained=config.pretrained,
        dropout=config.dropout,
        weights_path=config.weights_path,
        torch_home=config.torch_home,
    ).to(device)

    freeze_mobilenet_backbone(model)
    optimizer = torch.optim.AdamW(
        get_mobilenet_parameter_groups(model, backbone_lr=0.0, head_lr=config.warmup_lr),
        weight_decay=config.weight_decay,
    )
    scheduler: torch.optim.lr_scheduler.CosineAnnealingLR | None = None
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled) if device.type == "cuda" else None

    output_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = output_dir / MOBILENET_CHECKPOINT_NAME
    history_path = output_dir / MOBILENET_HISTORY_NAME
    threshold_analysis_path = output_dir / MOBILENET_THRESHOLD_ANALYSIS_NAME
    config_path = output_dir / MOBILENET_CONFIG_NAME

    finetune_active = bool(config.finetune_tail and config.epochs > config.warmup_epochs)
    best_rank: tuple[int, float, float, float, float] | None = None
    best_epoch = 0
    best_val_loss = float("inf")
    epochs_no_improve = 0
    stopped_early = False
    history: list[dict[str, object]] = []

    run_start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    try:
        for epoch in range(1, config.epochs + 1):
            epoch_start = time.perf_counter()
            if config.finetune_tail and epoch == config.warmup_epochs + 1:
                unfreeze_mobilenet_tail(model, from_block=config.unfreeze_from_block)
                optimizer = torch.optim.AdamW(
                    get_mobilenet_parameter_groups(
                        model, backbone_lr=config.backbone_lr, head_lr=config.head_lr
                    ),
                    weight_decay=config.weight_decay,
                )
                remaining_epochs = max(1, config.epochs - config.warmup_epochs)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=remaining_epochs
                )

            stage = (
                "warmup"
                if (not config.finetune_tail or epoch <= config.warmup_epochs)
                else "finetune"
            )
            train_metrics = train_one_epoch(
                model=model,
                loader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                device=device,
                scaler=scaler,
                grad_accum_steps=config.grad_accum_steps,
                use_amp=amp_enabled,
            )
            val_loss, val_probs, val_labels = evaluate_loader(
                model=model,
                loader=val_loader,
                criterion=criterion,
                device=device,
                use_amp=amp_enabled,
            )
            val_default = compute_binary_metrics(val_labels, val_probs, threshold=0.50)
            val_default["loss"] = val_loss

            tuning = tune_threshold_recall_constrained(
                val_labels,
                val_probs,
                min_accuracy=config.min_val_accuracy,
                min_threshold=0.01,
                max_threshold=0.99,
                step=0.01,
            )
            val_selected = dict(tuning["best_metrics"])
            val_selected["loss"] = val_loss
            candidate_rank = _selection_rank(tuning, val_loss=val_loss)

            if scheduler is not None:
                scheduler.step()

            lr_snapshot = {
                str(g.get("name", f"group_{idx}")): float(g["lr"])
                for idx, g in enumerate(optimizer.param_groups)
            }
            epoch_seconds = round(time.perf_counter() - epoch_start, 3)
            peak_mem_mb = (
                round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
                if device.type == "cuda"
                else None
            )

            history.append(
                {
                    "epoch": epoch,
                    "stage": stage,
                    "duration_sec": epoch_seconds,
                    "peak_gpu_memory_mb": peak_mem_mb,
                    "lr": lr_snapshot,
                    "train": train_metrics,
                    "val_default_0_50": val_default,
                    "val_selected": val_selected,
                    "selected_threshold": float(tuning["best_threshold"]),
                    "accuracy_constraint_satisfied": bool(tuning["constraint_satisfied"]),
                }
            )

            eligible_for_checkpoint = (not finetune_active) or (stage == "finetune")
            if eligible_for_checkpoint:
                if best_rank is None or candidate_rank > best_rank:
                    best_rank = candidate_rank
                    best_epoch = epoch
                    best_val_loss = val_loss
                    epochs_no_improve = 0
                    torch.save(
                        {
                            "architecture": MOBILENET_ARCH,
                            "epoch": epoch,
                            "stage": stage,
                            "model_state_dict": model.state_dict(),
                            "best_val_loss": best_val_loss,
                            "best_threshold": float(tuning["best_threshold"]),
                            "accuracy_constraint_satisfied": bool(tuning["constraint_satisfied"]),
                            "min_val_accuracy": config.min_val_accuracy,
                            "val_metrics_default_0_50": val_default,
                            "val_metrics_selected": val_selected,
                            "pos_weight": pos_weight_val,
                            "preprocessing": preprocessing_meta,
                            "config": _serializable_config(config),
                        },
                        best_ckpt_path,
                    )
                else:
                    epochs_no_improve += 1

            status_tag = "OK" if tuning["constraint_satisfied"] else "ACC<0.92"
            mem_str = f" peak_vram={peak_mem_mb:.1f}MB" if peak_mem_mb is not None else ""
            print(
                f"MNv3 Epoch {epoch:02d}/{config.epochs:02d} [{stage} | {status_tag}] | "
                f"train_loss={train_metrics['loss']:.4f} val_loss={val_loss:.4f} | "
                f"thr={tuning['best_threshold']:.2f} Acc={val_selected['accuracy']:.4f} "
                f"P={val_selected['precision']:.4f} R={val_selected['recall']:.4f} "
                f"FNR={val_selected['fnr']:.4f}{mem_str} ({epoch_seconds:.1f}s)"
            )

            if eligible_for_checkpoint and config.patience > 0 and epochs_no_improve >= config.patience:
                stopped_early = True
                print(
                    f"Early stopping triggered at epoch {epoch} "
                    f"(no validation selection improvement for {config.patience} epochs)."
                )
                break
    except torch.OutOfMemoryError as exc:
        if device.type == "cuda":
            alloc_mb = torch.cuda.memory_allocated(device) / (1024 ** 2)
            reserved_mb = torch.cuda.memory_reserved(device) / (1024 ** 2)
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            torch.cuda.empty_cache()
            raise RuntimeError(
                f"CUDA out of memory during MobileNetV3 training "
                f"(allocated={alloc_mb:.1f}MB, reserved={reserved_mb:.1f}MB, peak={peak_mb:.1f}MB)."
            ) from exc
        raise

    # Reload best checkpoint and compute final validation + per-class analysis.
    best_model, best_ckpt, _ = load_mobilenet_checkpoint(
        best_ckpt_path, dropout=config.dropout, map_location=device
    )
    best_model = best_model.to(device)
    reloaded_val_loss, val_probs, val_labels = evaluate_loader(
        model=best_model,
        loader=val_loader,
        criterion=criterion,
        device=device,
        use_amp=amp_enabled,
    )
    final_tuning = tune_threshold_recall_constrained(
        val_labels,
        val_probs,
        min_accuracy=config.min_val_accuracy,
        min_threshold=0.01,
        max_threshold=0.99,
        step=0.01,
    )
    selected_threshold = float(final_tuning["best_threshold"])
    constraint_satisfied = bool(final_tuning["constraint_satisfied"])

    val_metrics_default = compute_binary_metrics(val_labels, val_probs, threshold=0.50)
    val_metrics_default["loss"] = reloaded_val_loss
    val_metrics_selected = dict(final_tuning["best_metrics"])
    val_metrics_selected["loss"] = reloaded_val_loss

    val_per_class_default = compute_per_class_metrics(
        val_labels, val_probs, val_dataset.dagm_classes, threshold=0.50
    )
    val_per_class_selected = compute_per_class_metrics(
        val_labels, val_probs, val_dataset.dagm_classes, threshold=selected_threshold
    )
    val_fn_analysis = analyze_false_negatives(
        records=val_dataset.records,
        y_true=val_labels,
        y_prob=val_probs,
        selected_threshold=selected_threshold,
        default_threshold=0.50,
        dagm_class_filter=None,
    )

    total_duration_sec = round(time.perf_counter() - run_start, 3)
    peak_gpu_memory_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
        if device.type == "cuda"
        else None
    )

    target_recall_met = bool(
        constraint_satisfied and float(val_metrics_selected["recall"]) >= config.target_recall
    )
    best_ckpt["best_threshold"] = selected_threshold
    best_ckpt["accuracy_constraint_satisfied"] = constraint_satisfied
    best_ckpt["target_recall_met"] = target_recall_met
    best_ckpt["preprocessing"] = preprocessing_meta
    best_ckpt["val_metrics_default_0_50"] = val_metrics_default
    best_ckpt["val_metrics_selected"] = val_metrics_selected
    best_ckpt["val_per_class_default_0_50"] = val_per_class_default
    best_ckpt["val_per_class_selected"] = val_per_class_selected
    torch.save(best_ckpt, best_ckpt_path)
    checkpoint_sha256 = compute_file_sha256(best_ckpt_path)

    if not constraint_satisfied:
        print(
            f"WARNING: Validation accuracy did not reach >= {config.min_val_accuracy:.2f} "
            f"at any threshold in [0.01, 0.99]. Fallback threshold={selected_threshold:.2f} selected."
        )
    elif not target_recall_met:
        print(
            f"WARNING: Target recall >= {config.target_recall:.2f} was NOT met at accuracy >= "
            f"{config.min_val_accuracy:.2f} (val recall={val_metrics_selected['recall']:.4f})."
        )

    print(format_metrics_report(val_metrics_default, title="MobileNetV3 Val @ 0.50"))
    print(format_metrics_report(val_metrics_selected, title="MobileNetV3 Val (Selected)"))
    if val_per_class_selected:
        print(format_per_class_report(val_per_class_selected, title="MobileNetV3 Val Per-Class"))

    config_payload = {
        "architecture": MOBILENET_ARCH,
        "device": str(device),
        "amp_enabled": amp_enabled,
        "seed": config.seed,
        "pos_weight": pos_weight_val,
        "min_val_accuracy": config.min_val_accuracy,
        "target_recall": config.target_recall,
        "train_class_counts": train_dataset.class_counts(),
        "val_class_counts": val_dataset.class_counts(),
        "preprocessing": preprocessing_meta,
        "config": _serializable_config(config),
    }
    config_path.write_text(json.dumps(config_payload, indent=2), encoding="utf-8")

    threshold_payload = {
        "architecture": MOBILENET_ARCH,
        "best_epoch": best_epoch,
        "selected_threshold": selected_threshold,
        "min_val_accuracy": config.min_val_accuracy,
        "accuracy_constraint_satisfied": constraint_satisfied,
        "target_recall": config.target_recall,
        "target_recall_met": target_recall_met,
        "eligible_threshold_count": int(final_tuning["eligible_count"]),
        "val_metrics_default_0_50": val_metrics_default,
        "val_metrics_selected": val_metrics_selected,
        "val_per_class_default_0_50": val_per_class_default,
        "val_per_class_selected": val_per_class_selected,
        "val_false_negatives": val_fn_analysis,
        "threshold_sweep": final_tuning["sweep"],
    }
    threshold_analysis_path.write_text(
        json.dumps(threshold_payload, indent=2), encoding="utf-8"
    )

    history_payload = {
        "architecture": MOBILENET_ARCH,
        "checkpoint_path": str(best_ckpt_path),
        "checkpoint_sha256": checkpoint_sha256,
        "device": str(device),
        "amp_enabled": amp_enabled,
        "seed": config.seed,
        "pos_weight": pos_weight_val,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "stopped_early": stopped_early,
        "selected_threshold": selected_threshold,
        "min_val_accuracy": config.min_val_accuracy,
        "accuracy_constraint_satisfied": constraint_satisfied,
        "target_recall": config.target_recall,
        "target_recall_met": target_recall_met,
        "total_duration_sec": total_duration_sec,
        "peak_gpu_memory_mb": peak_gpu_memory_mb,
        "val_metrics_default_0_50": val_metrics_default,
        "val_metrics_selected": val_metrics_selected,
        "val_per_class_default_0_50": val_per_class_default,
        "val_per_class_selected": val_per_class_selected,
        "config": _serializable_config(config),
        "history": history,
    }
    history_path.write_text(json.dumps(history_payload, indent=2), encoding="utf-8")

    return {
        "output_dir": str(output_dir),
        "checkpoint_path": str(best_ckpt_path),
        "checkpoint_sha256": checkpoint_sha256,
        "history_path": str(history_path),
        "threshold_analysis_path": str(threshold_analysis_path),
        "config_path": str(config_path),
        "pos_weight": pos_weight_val,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "stopped_early": stopped_early,
        "selected_threshold": selected_threshold,
        "accuracy_constraint_satisfied": constraint_satisfied,
        "target_recall_met": target_recall_met,
        "total_duration_sec": total_duration_sec,
        "peak_gpu_memory_mb": peak_gpu_memory_mb,
        "val_metrics_default_0_50": val_metrics_default,
        "val_metrics_selected": val_metrics_selected,
        "val_per_class_selected": val_per_class_selected,
        "history": history,
    }


def evaluate_mobilenet(
    split: str = "val",
    checkpoint_path: Path = DEFAULT_MOBILENET_CHECKPOINT,
    manifest_path: Path | None = None,
    output_json: Path | None = None,
    project_root: Path = PROJECT_ROOT,
    batch_size: int = 16,
    num_workers: int = 2,
    use_amp: bool = True,
    device_name: str | None = None,
) -> dict[str, object]:
    """Explicit evaluation command (held-out test runs only when --split test is passed)."""
    if split not in {"val", "test"}:
        raise ValueError(f"split must be 'val' or 'test', got {split!r}")

    resolved_manifest = (
        Path(manifest_path)
        if manifest_path is not None
        else (Path(project_root) / "data" / "processed" / "dagm_1_6" / f"{split}.csv")
    )
    if split != "test" and _is_protected_test_manifest(resolved_manifest):
        raise ValueError(
            f"Refusing to evaluate protected test manifest under split={split!r}: {resolved_manifest}"
        )
    default_out = Path(checkpoint_path).parent / f"{split}_evaluation.json"
    out_path = Path(output_json) if output_json is not None else default_out
    assert_safe_mobilenet_output_dir(out_path.parent, project_root=project_root)

    device = (
        torch.device(device_name)
        if device_name is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    model, ckpt, ckpt_sha256 = load_mobilenet_checkpoint(
        checkpoint_path=checkpoint_path, map_location="cpu", weights_only=False
    )
    model = model.to(device)
    ckpt_cfg = ckpt.get("config", {})
    image_size = int(ckpt_cfg.get("image_size", 224)) if isinstance(ckpt_cfg, dict) else 224
    pos_weight_val = float(ckpt.get("pos_weight", 1.0))
    if "best_threshold" not in ckpt:
        raise ValueError(f"Checkpoint {checkpoint_path} is missing 'best_threshold'.")
    selected_threshold = float(ckpt["best_threshold"])

    dataset = DAGMDefectDataset(
        manifest_path=resolved_manifest,
        project_root=project_root,
        transform=build_transforms(image_size=image_size, is_train=False),
    )
    sources = {str(r["source_split"]) for r in dataset.records}
    if split == "test" and sources != {"Test"}:
        raise ValueError(
            f"Test evaluation requires official Test records only; got {sources}"
        )
    if split == "val" and "Test" in sources:
        raise ValueError(f"Validation evaluation cannot include Test records: {sources}")

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight_val], dtype=torch.float32, device=device)
    )

    t0 = time.perf_counter()
    eval_loss, probs, labels = evaluate_loader(
        model=model, loader=loader, criterion=criterion, device=device, use_amp=use_amp
    )
    infer_sec = round(time.perf_counter() - t0, 3)

    metrics_selected = compute_binary_metrics(labels, probs, threshold=selected_threshold)
    metrics_selected["loss"] = eval_loss
    metrics_default = compute_binary_metrics(labels, probs, threshold=0.50)
    metrics_default["loss"] = eval_loss
    per_class_selected = compute_per_class_metrics(
        labels, probs, dataset.dagm_classes, threshold=selected_threshold
    )
    per_class_default = compute_per_class_metrics(
        labels, probs, dataset.dagm_classes, threshold=0.50
    )
    fn_analysis = analyze_false_negatives(
        records=dataset.records,
        y_true=labels,
        y_prob=probs,
        selected_threshold=selected_threshold,
        default_threshold=0.50,
        dagm_class_filter=None,
    )

    print(format_metrics_report(metrics_default, title=f"MobileNetV3 {split.upper()} @ 0.50"))
    print(format_metrics_report(metrics_selected, title=f"MobileNetV3 {split.upper()} @ Selected"))
    if per_class_selected:
        print(format_per_class_report(per_class_selected, title=f"MobileNetV3 {split.upper()} Per-Class"))

    report = {
        "architecture": MOBILENET_ARCH,
        "benchmark_disclaimer": (
            "DAGM 2007 is a synthetic surface-defect benchmark, not actual Weave Perfect "
            "Apparel garment imagery."
        ),
        "split": split,
        "manifest": str(resolved_manifest),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": ckpt_sha256,
        "checkpoint_epoch": ckpt.get("epoch"),
        "device": str(device),
        "num_samples": len(dataset),
        "inference_duration_sec": infer_sec,
        "threshold_used": selected_threshold,
        "accuracy_constraint_satisfied_on_val": ckpt.get("accuracy_constraint_satisfied"),
        "target_recall_met_on_val": ckpt.get("target_recall_met"),
        "metrics_default_0_50": metrics_default,
        "metrics_at_selected_threshold": metrics_selected,
        "per_class_default_0_50": per_class_default,
        "per_class_at_selected_threshold": per_class_selected,
        "false_negatives": fn_analysis,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="MobileNetV3-Small binary defect classification training, export, and evaluation."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    tr = subparsers.add_parser(
        "train", help="Train MobileNetV3-Small on train.csv and val.csv only."
    )
    tr.add_argument(
        "--train-manifest",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "dagm_1_6" / "train.csv",
    )
    tr.add_argument(
        "--val-manifest",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "dagm_1_6" / "val.csv",
    )
    tr.add_argument("--output-dir", type=Path, default=DEFAULT_MOBILENET_OUTPUT_DIR)
    tr.add_argument("--torch-home", type=Path, default=DEFAULT_TORCH_HOME)
    tr.add_argument("--image-size", type=int, default=224)
    tr.add_argument("--batch-size", type=int, default=16)
    tr.add_argument("--grad-accum-steps", type=int, default=2)
    tr.add_argument("--epochs", type=int, default=24)
    tr.add_argument("--warmup-epochs", type=int, default=4)
    tr.add_argument("--no-finetune-tail", action="store_true")
    tr.add_argument("--unfreeze-from-block", type=int, default=9)
    tr.add_argument("--warmup-lr", type=float, default=1e-3)
    tr.add_argument("--backbone-lr", type=float, default=1e-4)
    tr.add_argument("--head-lr", type=float, default=5e-4)
    tr.add_argument("--weight-decay", type=float, default=1e-4)
    tr.add_argument("--dropout", type=float, default=0.2)
    tr.add_argument("--patience", type=int, default=6)
    tr.add_argument("--min-val-accuracy", type=float, default=0.92)
    tr.add_argument("--target-recall", type=float, default=0.91)
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--num-workers", type=int, default=2)
    tr.add_argument("--no-amp", action="store_true")
    tr.add_argument("--no-pretrained", action="store_true")
    tr.add_argument("--weights-path", type=Path, default=None)

    exp = subparsers.add_parser(
        "export", help="Export trained MobileNetV3-Small weights to FP16 + metadata JSON."
    )
    exp.add_argument("--checkpoint", type=Path, default=DEFAULT_MOBILENET_CHECKPOINT)
    exp.add_argument("--weights-out", type=Path, default=DEFAULT_MOBILENET_FP16_WEIGHTS)
    exp.add_argument("--metadata-out", type=Path, default=DEFAULT_MOBILENET_FP16_META)
    exp.add_argument(
        "--val-manifest",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "dagm_1_6" / "val.csv",
    )
    exp.add_argument("--parity-samples", type=int, default=16)

    expsel = subparsers.add_parser(
        "export-selective",
        help="Export selective-FP32 MobileNetV3-Small weights + full validation audit.",
    )
    expsel.add_argument("--checkpoint", type=Path, default=DEFAULT_MOBILENET_CHECKPOINT)
    expsel.add_argument(
        "--weights-out", type=Path, default=DEFAULT_MOBILENET_SELECTIVE_WEIGHTS
    )
    expsel.add_argument("--metadata-out", type=Path, default=DEFAULT_MOBILENET_SELECTIVE_META)
    expsel.add_argument(
        "--val-manifest",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "dagm_1_6" / "val.csv",
    )
    expsel.add_argument("--smoke-samples", type=int, default=16)
    expsel.add_argument("--batch-size", type=int, default=32)

    expfp32 = subparsers.add_parser(
        "export-fp32",
        help="Export Full FP32 weights-only MobileNetV3-Small state_dict + parity audit.",
    )
    expfp32.add_argument("--checkpoint", type=Path, default=DEFAULT_MOBILENET_CHECKPOINT)
    expfp32.add_argument(
        "--weights-out", type=Path, default=DEFAULT_MOBILENET_FP32_WEIGHTS
    )
    expfp32.add_argument("--metadata-out", type=Path, default=DEFAULT_MOBILENET_FP32_META)
    expfp32.add_argument(
        "--val-manifest",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "dagm_1_6" / "val.csv",
    )
    expfp32.add_argument("--batch-size", type=int, default=32)

    ev = subparsers.add_parser(
        "evaluate", help="Evaluate trained MobileNetV3-Small on val or held-out test split."
    )
    ev.add_argument("--split", choices=("val", "test"), default="val")
    ev.add_argument("--checkpoint", type=Path, default=DEFAULT_MOBILENET_CHECKPOINT)
    ev.add_argument("--manifest", type=Path, default=None)
    ev.add_argument("--output-json", type=Path, default=None)
    ev.add_argument("--batch-size", type=int, default=16)
    ev.add_argument("--num-workers", type=int, default=2)
    ev.add_argument("--no-amp", action="store_true")

    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.command == "train":
        cfg = MobileNetV3TrainConfig(
            train_manifest=args.train_manifest,
            val_manifest=args.val_manifest,
            output_dir=args.output_dir,
            torch_home=args.torch_home,
            image_size=args.image_size,
            batch_size=args.batch_size,
            grad_accum_steps=args.grad_accum_steps,
            epochs=args.epochs,
            warmup_epochs=args.warmup_epochs,
            finetune_tail=not args.no_finetune_tail,
            unfreeze_from_block=args.unfreeze_from_block,
            warmup_lr=args.warmup_lr,
            backbone_lr=args.backbone_lr,
            head_lr=args.head_lr,
            weight_decay=args.weight_decay,
            dropout=args.dropout,
            patience=args.patience,
            min_val_accuracy=args.min_val_accuracy,
            target_recall=args.target_recall,
            seed=args.seed,
            num_workers=args.num_workers,
            use_amp=not args.no_amp,
            pretrained=not args.no_pretrained,
            weights_path=args.weights_path,
        )
        run_mobilenet_training(cfg)
    elif args.command == "export":
        metadata = export_mobilenet_fp16(
            checkpoint_path=args.checkpoint,
            export_weights_path=args.weights_out,
            metadata_json_path=args.metadata_out,
            val_manifest=args.val_manifest,
            parity_max_samples=args.parity_samples,
        )
        print(
            f"Exported FP16 weights: {metadata['artifact']['weights_path']} "
            f"({metadata['artifact']['size_bytes']} bytes / "
            f"{metadata['artifact']['size_mib_binary']:.4f} MiB, "
            f"below_10mb={metadata['artifact']['below_10mb_portal_limit']}, "
            f"parity_passed={metadata['parity_verification']['passed']})"
        )
    elif args.command == "export-selective":
        metadata = export_mobilenet_selective_fp32(
            checkpoint_path=args.checkpoint,
            export_weights_path=args.weights_out,
            metadata_json_path=args.metadata_out,
            val_manifest=args.val_manifest,
            smoke_test_samples=args.smoke_samples,
            batch_size=args.batch_size,
        )
        sel = metadata["selective_fp32_export"]
        audit = metadata["full_validation_parity_audit"]
        print(
            f"Exported selective-FP32 weights: {sel['weights_path']} "
            f"({sel['size_bytes']} bytes / {sel['size_mib_binary']:.4f} MiB, "
            f"below_10mb={sel['below_10mb_portal_limit']}, "
            f"smoke_passed={metadata['parity_smoke_test_subset']['passed']}, "
            f"full_val_passed={audit['passed']})"
        )
    elif args.command == "export-fp32":
        metadata = export_mobilenet_fp32(
            checkpoint_path=args.checkpoint,
            export_weights_path=args.weights_out,
            metadata_json_path=args.metadata_out,
            val_manifest=args.val_manifest,
            batch_size=args.batch_size,
        )
        art = metadata["artifact"]
        parity = metadata["parity_verification"]
        print(
            f"Exported Full FP32 weights: {art['weights_path']} "
            f"({art['size_bytes']} bytes / {art['size_mib_binary']:.4f} MiB, "
            f"below_10mb={art['below_10mb_portal_limit']}, "
            f"exact_zero_diff={parity['exact_zero_diff_verified']}, "
            f"sha256={art['weights_sha256']})"
        )
    elif args.command == "evaluate":
        evaluate_mobilenet(
            split=args.split,
            checkpoint_path=args.checkpoint,
            manifest_path=args.manifest,
            output_json=args.output_json,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            use_amp=not args.no_amp,
        )


if __name__ == "__main__":
    main()
