"""ResNet50 training pipeline for DAGM 2007 Class 1 garment defect detection."""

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

from src.data.dataset import DAGMDefectDataset, build_transforms
from src.data.prepare_dataset import ALLOWED_DAGM_CLASSES, PROJECT_ROOT
from src.models.resnet50 import (
    DEFAULT_TORCH_HOME,
    build_resnet50_classifier,
    configure_torch_home,
    freeze_backbone,
    get_parameter_groups,
    set_stage_eval_modes,
    unfreeze_layers,
)
from src.training.metrics import (
    compute_binary_metrics,
    compute_per_class_metrics,
    format_metrics_report,
    format_per_class_report,
    tune_threshold_f2,
)


@dataclass
class TrainConfig:
    """Configuration for ResNet50 transfer learning on train.csv and val.csv only."""

    project_root: Path = PROJECT_ROOT
    train_manifest: Path = PROJECT_ROOT / "data" / "processed" / "train.csv"
    val_manifest: Path = PROJECT_ROOT / "data" / "processed" / "val.csv"
    checkpoint_dir: Path = PROJECT_ROOT / "checkpoints"
    torch_home: Path = DEFAULT_TORCH_HOME
    image_size: int = 224
    batch_size: int = 16
    grad_accum_steps: int = 2
    epochs: int = 20
    warmup_epochs: int = 3
    warmup_lr: float = 1e-3
    backbone_lr: float = 1e-4
    head_lr: float = 5e-4
    weight_decay: float = 1e-4
    dropout: float = 0.3
    patience: int = 6
    seed: int = 42
    num_workers: int = 2
    use_amp: bool = True
    pretrained: bool = True
    weights_path: Path | None = None
    deterministic: bool = True
    device: str | None = None


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Set Python, NumPy, and PyTorch random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _validate_non_test_manifests(
    train_dataset: DAGMDefectDataset,
    val_dataset: DAGMDefectDataset,
    train_manifest: Path,
    val_manifest: Path,
) -> None:
    allowed = {f"Class{c}" for c in ALLOWED_DAGM_CLASSES}
    for path, ds, name in (
        (train_manifest, train_dataset, "train"),
        (val_manifest, val_dataset, "val"),
    ):
        if Path(path).name.lower() == "test.csv":
            raise ValueError(f"Training pipeline must never load test.csv ({path}).")
        sources = {str(r["source_split"]) for r in ds.records}
        if "Test" in sources:
            raise ValueError(f"{name} manifest contains official Test samples: {sources}")
        bad_classes = {c for c in ds.dagm_classes if c and c not in allowed}
        if bad_classes:
            raise ValueError(
                f"{name} manifest contains disallowed DAGM classes {sorted(bad_classes)}."
            )


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler | None,
    grad_accum_steps: int = 1,
    use_amp: bool = True,
) -> dict[str, object]:
    """Train for a single epoch with optional CUDA AMP and gradient accumulation."""
    if grad_accum_steps < 1:
        raise ValueError(f"grad_accum_steps must be >= 1, got {grad_accum_steps}")

    amp_enabled = bool(use_amp and device.type == "cuda")
    model.train()
    set_stage_eval_modes(model)

    total_loss = 0.0
    total_samples = 0
    all_probs: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    num_batches = len(loader)
    optimizer.zero_grad(set_to_none=True)

    for batch_idx, (images, labels) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        labels_float = labels.to(device, dtype=torch.float32, non_blocking=True).unsqueeze(1)

        window_start = (batch_idx // grad_accum_steps) * grad_accum_steps
        window_size = min(grad_accum_steps, num_batches - window_start)

        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, labels_float)
            scaled_loss = loss / float(window_size)

        if scaler is not None and amp_enabled:
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        is_window_end = ((batch_idx + 1) % grad_accum_steps == 0) or (
            batch_idx + 1 == num_batches
        )
        if is_window_end:
            if scaler is not None and amp_enabled:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        batch_size_actual = int(images.size(0))
        total_loss += float(loss.detach().item()) * batch_size_actual
        total_samples += batch_size_actual
        probs = torch.sigmoid(logits.detach().float()).squeeze(1).cpu().numpy()
        all_probs.append(probs)
        all_labels.append(labels.numpy())

    avg_loss = total_loss / max(1, total_samples)
    y_prob = np.concatenate(all_probs) if all_probs else np.empty(0, dtype=np.float32)
    y_true = np.concatenate(all_labels) if all_labels else np.empty(0, dtype=np.int64)
    metrics = compute_binary_metrics(y_true, y_prob, threshold=0.5)
    metrics["loss"] = avg_loss
    return metrics


@torch.inference_mode()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool = True,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Evaluate model on a DataLoader and return (avg_loss, probs, labels)."""
    amp_enabled = bool(use_amp and device.type == "cuda")
    model.eval()

    total_loss = 0.0
    total_samples = 0
    all_probs: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels_float = labels.to(device, dtype=torch.float32, non_blocking=True).unsqueeze(1)

        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, labels_float)

        batch_size_actual = int(images.size(0))
        total_loss += float(loss.item()) * batch_size_actual
        total_samples += batch_size_actual
        probs = torch.sigmoid(logits.float()).squeeze(1).cpu().numpy()
        all_probs.append(probs)
        all_labels.append(labels.numpy())

    avg_loss = total_loss / max(1, total_samples)
    y_prob = np.concatenate(all_probs) if all_probs else np.empty(0, dtype=np.float32)
    y_true = np.concatenate(all_labels) if all_labels else np.empty(0, dtype=np.int64)
    return avg_loss, y_prob, y_true


def _serializable_config(config: TrainConfig) -> dict[str, object]:
    raw = asdict(config)
    return {
        k: str(v) if isinstance(v, Path) else v
        for k, v in raw.items()
    }


def run_training(config: TrainConfig) -> dict[str, object]:
    """Execute Stage 1 warmup + Stage 2 fine-tuning, best checkpointing, and F2 threshold tuning."""
    set_seed(config.seed, deterministic=config.deterministic)
    if config.pretrained and config.weights_path is None:
        configure_torch_home(config.torch_home)

    if config.device is not None:
        device = torch.device(config.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
    _validate_non_test_manifests(
        train_dataset, val_dataset, config.train_manifest, config.val_manifest
    )

    loader_generator = torch.Generator()
    loader_generator.manual_seed(config.seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=pin_memory,
        generator=loader_generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=pin_memory,
    )

    pos_weight_value = train_dataset.compute_pos_weight()
    pos_weight_tensor = torch.tensor([pos_weight_value], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)

    model = build_resnet50_classifier(
        pretrained=config.pretrained,
        dropout=config.dropout,
        weights_path=config.weights_path,
        torch_home=config.torch_home,
    ).to(device)

    config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_checkpoint_path = config.checkpoint_dir / "best_resnet50.pt"
    history_path = config.checkpoint_dir / "training_history.json"

    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled) if device.type == "cuda" else None

    warmup_epochs = max(0, min(config.warmup_epochs, config.epochs))
    if warmup_epochs > 0:
        freeze_backbone(model)
        optimizer = torch.optim.AdamW(
            get_parameter_groups(model, backbone_lr=0.0, head_lr=config.warmup_lr),
            weight_decay=config.weight_decay,
        )
    else:
        unfreeze_layers(model, ("layer3", "layer4"))
        optimizer = torch.optim.AdamW(
            get_parameter_groups(model, backbone_lr=config.backbone_lr, head_lr=config.head_lr),
            weight_decay=config.weight_decay,
        )

    scheduler: torch.optim.lr_scheduler.CosineAnnealingLR | None = None
    if warmup_epochs == 0 and config.epochs > 0:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, config.epochs)
        )

    best_val_loss = float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    history: list[dict[str, object]] = []
    stopped_early = False

    run_start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    try:
        for epoch in range(1, config.epochs + 1):
            epoch_start = time.perf_counter()

            if warmup_epochs > 0 and epoch == warmup_epochs + 1:
                unfreeze_layers(model, ("layer3", "layer4"))
                optimizer = torch.optim.AdamW(
                    get_parameter_groups(
                        model, backbone_lr=config.backbone_lr, head_lr=config.head_lr
                    ),
                    weight_decay=config.weight_decay,
                )
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=max(1, config.epochs - warmup_epochs)
                )
                epochs_no_improve = 0

            stage = "warmup" if epoch <= warmup_epochs else "finetune"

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
            val_metrics = compute_binary_metrics(val_labels, val_probs, threshold=0.5)
            val_metrics["loss"] = val_loss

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

            record = {
                "epoch": epoch,
                "stage": stage,
                "duration_sec": epoch_seconds,
                "peak_gpu_memory_mb": peak_mem_mb,
                "lr": lr_snapshot,
                "train": train_metrics,
                "val": val_metrics,
            }
            history.append(record)

            improved = val_loss < best_val_loss
            if improved:
                best_val_loss = val_loss
                best_epoch = epoch
                epochs_no_improve = 0
                torch.save(
                    {
                        "epoch": epoch,
                        "stage": stage,
                        "model_state_dict": model.state_dict(),
                        "best_val_loss": best_val_loss,
                        "val_metrics_default": val_metrics,
                        "pos_weight": pos_weight_value,
                        "best_threshold": 0.5,
                        "config": _serializable_config(config),
                    },
                    best_checkpoint_path,
                )
            elif epoch > warmup_epochs:
                epochs_no_improve += 1

            mem_str = f" peak_vram={peak_mem_mb:.1f}MB" if peak_mem_mb is not None else ""
            print(
                f"Epoch {epoch:02d}/{config.epochs:02d} [{stage}] | "
                f"train_loss={train_metrics['loss']:.4f} val_loss={val_loss:.4f} | "
                f"val_P={val_metrics['precision']:.3f} val_R={val_metrics['recall']:.3f} "
                f"val_F1={val_metrics['f1']:.3f} val_F2={val_metrics['f2']:.3f} "
                f"val_FNR={val_metrics['fnr']:.3f}{mem_str} ({epoch_seconds:.1f}s)"
            )

            if epoch > warmup_epochs and config.patience > 0 and epochs_no_improve >= config.patience:
                stopped_early = True
                print(
                    f"Early stopping triggered at epoch {epoch} "
                    f"(no val_loss improvement for {config.patience} fine-tuning epochs)."
                )
                break
    except torch.OutOfMemoryError as exc:
        if device.type == "cuda":
            alloc_mb = torch.cuda.memory_allocated(device) / (1024 ** 2)
            reserved_mb = torch.cuda.memory_reserved(device) / (1024 ** 2)
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            torch.cuda.empty_cache()
            raise RuntimeError(
                f"CUDA out of memory during training "
                f"(allocated={alloc_mb:.1f}MB, reserved={reserved_mb:.1f}MB, peak={peak_mb:.1f}MB). "
                "Approved hyperparameters were not altered."
            ) from exc
        raise

    # Reload best checkpoint by lowest val_loss, then tune threshold on val.csv using F2.
    best_ckpt = torch.load(best_checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    best_val_loss_reloaded, best_val_probs, best_val_labels = evaluate_loader(
        model=model,
        loader=val_loader,
        criterion=criterion,
        device=device,
        use_amp=amp_enabled,
    )
    default_val_metrics = compute_binary_metrics(best_val_labels, best_val_probs, threshold=0.5)
    default_val_metrics["loss"] = best_val_loss_reloaded

    tuning = tune_threshold_f2(
        best_val_labels,
        best_val_probs,
        min_threshold=0.01,
        max_threshold=0.99,
        step=0.01,
    )
    best_threshold = float(tuning["best_threshold"])
    tuned_val_metrics = dict(tuning["best_metrics"])
    tuned_val_metrics["loss"] = best_val_loss_reloaded

    val_dagm_classes = val_dataset.dagm_classes
    per_class_default = compute_per_class_metrics(
        best_val_labels, best_val_probs, val_dagm_classes, threshold=0.5
    )
    per_class_tuned = compute_per_class_metrics(
        best_val_labels, best_val_probs, val_dagm_classes, threshold=best_threshold
    )

    total_duration_sec = round(time.perf_counter() - run_start, 3)
    peak_gpu_memory_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
        if device.type == "cuda"
        else None
    )

    best_ckpt["best_threshold"] = best_threshold
    best_ckpt["val_metrics_default"] = default_val_metrics
    best_ckpt["val_metrics_tuned"] = tuned_val_metrics
    best_ckpt["val_per_class_default"] = per_class_default
    best_ckpt["val_per_class_tuned"] = per_class_tuned
    torch.save(best_ckpt, best_checkpoint_path)

    print(format_metrics_report(default_val_metrics, title="Best Checkpoint Val @ 0.50"))
    print(format_metrics_report(tuned_val_metrics, title="Best Checkpoint Val (F2-Tuned)"))
    if per_class_tuned:
        print(format_per_class_report(per_class_tuned, title="Val Per-Class (F2-Tuned)"))
    print(
        f"Training finished in {total_duration_sec:.2f}s | "
        f"best_epoch={best_epoch}, best_val_loss={best_val_loss:.4f}, "
        f"peak_gpu_memory_mb={peak_gpu_memory_mb}"
    )

    summary = {
        "device": str(device),
        "amp_enabled": amp_enabled,
        "seed": config.seed,
        "pos_weight": pos_weight_value,
        "train_class_counts": train_dataset.class_counts(),
        "val_class_counts": val_dataset.class_counts(),
        "train_class_breakdown": train_dataset.class_breakdown(),
        "val_class_breakdown": val_dataset.class_breakdown(),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "stopped_early": stopped_early,
        "best_threshold": best_threshold,
        "total_duration_sec": total_duration_sec,
        "peak_gpu_memory_mb": peak_gpu_memory_mb,
        "val_metrics_default": default_val_metrics,
        "val_metrics_tuned": tuned_val_metrics,
        "val_per_class_default": per_class_default,
        "val_per_class_tuned": per_class_tuned,
        "config": _serializable_config(config),
        "history": history,
    }
    history_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(
        description="Train ResNet50 binary classifier on DAGM 2007 (train/val only)."
    )
    parser.add_argument(
        "--train-manifest",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "train.csv",
    )
    parser.add_argument(
        "--val-manifest",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "val.csv",
    )
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--warmup-lr", type=float, default=1e-3)
    parser.add_argument("--backbone-lr", type=float, default=1e-4)
    parser.add_argument("--head-lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--weights-path", type=Path, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=PROJECT_ROOT / "checkpoints")
    parser.add_argument("--torch-home", type=Path, default=DEFAULT_TORCH_HOME)
    args = parser.parse_args()

    return TrainConfig(
        train_manifest=args.train_manifest,
        val_manifest=args.val_manifest,
        checkpoint_dir=args.checkpoint_dir,
        torch_home=args.torch_home,
        image_size=args.image_size,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        warmup_lr=args.warmup_lr,
        backbone_lr=args.backbone_lr,
        head_lr=args.head_lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        patience=args.patience,
        seed=args.seed,
        num_workers=args.num_workers,
        use_amp=not args.no_amp,
        pretrained=not args.no_pretrained,
        weights_path=args.weights_path,
    )


def main() -> None:
    config = parse_args()
    run_training(config)


if __name__ == "__main__":
    main()
