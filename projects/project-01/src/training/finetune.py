"""Week 3 recall-focused fine-tuning and held-out evaluation workflow."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.dataset import DAGMDefectDataset, build_transforms
from src.data.prepare_dataset import ALLOWED_DAGM_CLASSES, PROJECT_ROOT
from src.models.resnet50 import (
    get_parameter_groups,
    load_checkpoint_into_classifier,
    unfreeze_layers,
)
from src.training.metrics import (
    analyze_false_negatives,
    compute_binary_metrics,
    compute_per_class_metrics,
    format_metrics_report,
    format_per_class_report,
    tune_threshold_recall_constrained,
)
from src.training.train import (
    _validate_non_test_manifests,
    evaluate_loader,
    set_seed,
    train_one_epoch,
)

DEFAULT_WEEK1_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "dagm_1_6" / "best_resnet50.pt"
DEFAULT_WEEK1_HISTORY = PROJECT_ROOT / "checkpoints" / "dagm_1_6" / "training_history.json"
DEFAULT_WEEK1_TEST_EVAL = PROJECT_ROOT / "checkpoints" / "dagm_1_6" / "test_evaluation.json"
DEFAULT_WEEK3_OUTPUT_DIR = PROJECT_ROOT / "checkpoints" / "week3_recall"

WEEK3_CHECKPOINT_NAME = "best_week3_recall.pt"
WEEK3_HISTORY_NAME = "week3_training_history.json"
WEEK3_THRESHOLD_ANALYSIS_NAME = "week3_validation_threshold_analysis.json"
WEEK3_CONFIG_NAME = "week3_experiment_config.json"
WEEK3_TEST_EVAL_NAME = "week3_test_evaluation.json"
WEEK3_COMPARISON_NAME = "week3_pos_weight_comparison.json"


@dataclass
class Week3FinetuneConfig:
    """Configuration for Week 3 recall-focused fine-tuning (train/val only)."""

    project_root: Path = PROJECT_ROOT
    source_checkpoint: Path = DEFAULT_WEEK1_CHECKPOINT
    week1_history_path: Path = DEFAULT_WEEK1_HISTORY
    train_manifest: Path = PROJECT_ROOT / "data" / "processed" / "dagm_1_6" / "train.csv"
    val_manifest: Path = PROJECT_ROOT / "data" / "processed" / "dagm_1_6" / "val.csv"
    output_dir: Path = DEFAULT_WEEK3_OUTPUT_DIR
    image_size: int = 224
    batch_size: int = 16
    grad_accum_steps: int = 2
    epochs: int = 12
    patience: int = 5
    backbone_lr: float = 2e-5
    head_lr: float = 1e-4
    weight_decay: float = 1e-4
    dropout: float = 0.3
    pos_weight_multiplier: float = 1.0
    min_val_accuracy: float = 0.92
    target_recall: float = 0.91
    trainable_layers: tuple[str, ...] = ("layer3", "layer4")
    seed: int = 42
    num_workers: int = 2
    use_amp: bool = True
    deterministic: bool = True
    device: str | None = None


def _assert_safe_week3_output_dir(output_dir: Path, project_root: Path = PROJECT_ROOT) -> None:
    """Prevent accidental overwriting of Week 1 checkpoints directories."""
    resolved = Path(output_dir).resolve()
    week1_root_dir = (Path(project_root) / "checkpoints").resolve()
    week1_dagm_dir = (week1_root_dir / "dagm_1_6").resolve()
    if resolved == week1_root_dir or resolved.is_relative_to(week1_dagm_dir):
        raise ValueError(
            f"Refusing to write Week 3 artifacts into protected Week 1 directory: {resolved}"
        )


def _serializable_config(config: Week3FinetuneConfig) -> dict[str, object]:
    raw = asdict(config)
    out: dict[str, object] = {}
    for key, val in raw.items():
        if isinstance(val, Path):
            out[key] = str(val)
        elif isinstance(val, tuple):
            out[key] = list(val)
        else:
            out[key] = val
    return out


def _selection_rank(
    tuning_result: dict[str, object],
    val_loss: float,
) -> tuple[int, float, float, float, float]:
    """Rank candidate epochs: constraint first, then recall, precision, accuracy, -val_loss."""
    m = tuning_result["best_metrics"]
    return (
        1 if tuning_result["constraint_satisfied"] else 0,
        round(float(m["recall"]), 12),
        round(float(m["precision"]), 12),
        round(float(m["accuracy"]), 12),
        -round(float(val_loss), 12),
    )


def _load_optional_json(path: Path | None) -> dict[str, object] | None:
    if path is None or not Path(path).is_file():
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


def run_week3_finetune(config: Week3FinetuneConfig) -> dict[str, object]:
    """Resume from Week 1 checkpoint and fine-tune for recall on train/val only."""
    if config.pos_weight_multiplier <= 0.0:
        raise ValueError(
            f"pos_weight_multiplier must be > 0, got {config.pos_weight_multiplier}"
        )
    if config.epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {config.epochs}")

    _assert_safe_week3_output_dir(config.output_dir, project_root=config.project_root)
    set_seed(config.seed, deterministic=config.deterministic)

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

    base_pos_weight = train_dataset.compute_pos_weight()
    effective_pos_weight = base_pos_weight * config.pos_weight_multiplier
    pos_weight_tensor = torch.tensor(
        [effective_pos_weight], dtype=torch.float32, device=device
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)

    model, source_ckpt, source_ckpt_sha256 = load_checkpoint_into_classifier(
        checkpoint_path=config.source_checkpoint,
        dropout=config.dropout,
        map_location="cpu",
    )
    model = model.to(device)
    unfreeze_layers(model, config.trainable_layers)

    param_groups = get_parameter_groups(
        model, backbone_lr=config.backbone_lr, head_lr=config.head_lr
    )
    optimizer = torch.optim.AdamW(param_groups, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, config.epochs)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled) if device.type == "cuda" else None

    config.output_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = config.output_dir / WEEK3_CHECKPOINT_NAME
    history_path = config.output_dir / WEEK3_HISTORY_NAME
    threshold_analysis_path = config.output_dir / WEEK3_THRESHOLD_ANALYSIS_NAME
    config_path = config.output_dir / WEEK3_CONFIG_NAME

    # Epoch 0 reference evaluation of the loaded Week 1 checkpoint before updates.
    epoch0_loss, epoch0_probs, epoch0_labels = evaluate_loader(
        model=model,
        loader=val_loader,
        criterion=criterion,
        device=device,
        use_amp=amp_enabled,
    )
    epoch0_default = compute_binary_metrics(epoch0_labels, epoch0_probs, threshold=0.50)
    epoch0_default["loss"] = epoch0_loss
    epoch0_tuned = tune_threshold_recall_constrained(
        epoch0_labels, epoch0_probs, min_accuracy=config.min_val_accuracy
    )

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

            if best_rank is None or candidate_rank > best_rank:
                best_rank = candidate_rank
                best_epoch = epoch
                best_val_loss = val_loss
                epochs_no_improve = 0
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "best_val_loss": best_val_loss,
                        "best_threshold": float(tuning["best_threshold"]),
                        "accuracy_constraint_satisfied": bool(tuning["constraint_satisfied"]),
                        "min_val_accuracy": config.min_val_accuracy,
                        "val_metrics_default_0_50": val_default,
                        "val_metrics_selected": val_selected,
                        "pos_weight": effective_pos_weight,
                        "base_pos_weight": base_pos_weight,
                        "pos_weight_multiplier": config.pos_weight_multiplier,
                        "source_checkpoint": str(config.source_checkpoint),
                        "source_checkpoint_sha256": source_ckpt_sha256,
                        "source_checkpoint_epoch": source_ckpt.get("epoch"),
                        "config": _serializable_config(config),
                    },
                    best_ckpt_path,
                )
            else:
                epochs_no_improve += 1

            status_tag = "OK" if tuning["constraint_satisfied"] else "ACC<0.92"
            mem_str = f" peak_vram={peak_mem_mb:.1f}MB" if peak_mem_mb is not None else ""
            print(
                f"W3 Epoch {epoch:02d}/{config.epochs:02d} [{status_tag}] | "
                f"train_loss={train_metrics['loss']:.4f} val_loss={val_loss:.4f} | "
                f"thr={tuning['best_threshold']:.2f} Acc={val_selected['accuracy']:.4f} "
                f"P={val_selected['precision']:.4f} R={val_selected['recall']:.4f} "
                f"FNR={val_selected['fnr']:.4f}{mem_str} ({epoch_seconds:.1f}s)"
            )

            if config.patience > 0 and epochs_no_improve >= config.patience:
                stopped_early = True
                print(
                    f"Early stopping triggered at epoch {epoch} "
                    f"(no recall-constrained selection improvement for {config.patience} epochs)."
                )
                break
    except torch.OutOfMemoryError as exc:
        if device.type == "cuda":
            alloc_mb = torch.cuda.memory_allocated(device) / (1024 ** 2)
            reserved_mb = torch.cuda.memory_reserved(device) / (1024 ** 2)
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            torch.cuda.empty_cache()
            raise RuntimeError(
                f"CUDA out of memory during Week 3 fine-tuning "
                f"(allocated={alloc_mb:.1f}MB, reserved={reserved_mb:.1f}MB, peak={peak_mb:.1f}MB)."
            ) from exc
        raise

    # Reload best Week 3 checkpoint and generate complete validation analysis.
    best_model, best_ckpt, _ = load_checkpoint_into_classifier(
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

    class5_error_analysis = analyze_false_negatives(
        records=val_dataset.records,
        y_true=val_labels,
        y_prob=val_probs,
        selected_threshold=selected_threshold,
        default_threshold=0.50,
        dagm_class_filter="Class5",
    )
    all_val_fn_analysis = analyze_false_negatives(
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

    best_ckpt["best_threshold"] = selected_threshold
    best_ckpt["accuracy_constraint_satisfied"] = constraint_satisfied
    best_ckpt["val_metrics_default_0_50"] = val_metrics_default
    best_ckpt["val_metrics_selected"] = val_metrics_selected
    best_ckpt["val_per_class_default_0_50"] = val_per_class_default
    best_ckpt["val_per_class_selected"] = val_per_class_selected
    torch.save(best_ckpt, best_ckpt_path)

    week1_hist = _load_optional_json(config.week1_history_path)
    week1_val_ref = (
        {
            "best_epoch": week1_hist.get("best_epoch"),
            "best_threshold": week1_hist.get("best_threshold"),
            "val_metrics_tuned": week1_hist.get("val_metrics_tuned"),
            "val_per_class_tuned": week1_hist.get("val_per_class_tuned"),
        }
        if week1_hist is not None
        else None
    )

    if not constraint_satisfied:
        print(
            f"WARNING: No threshold in [0.01, 0.99] achieved accuracy >= {config.min_val_accuracy:.2f}. "
            f"Fallback threshold={selected_threshold:.2f} selected."
        )
    print(format_metrics_report(val_metrics_default, title="Week 3 Val @ 0.50"))
    print(format_metrics_report(val_metrics_selected, title="Week 3 Val (Recall-Selected)"))
    if val_per_class_selected:
        print(format_per_class_report(val_per_class_selected, title="Week 3 Val Per-Class"))

    target_recall_met = bool(
        constraint_satisfied and float(val_metrics_selected["recall"]) >= config.target_recall
    )

    experiment_config_payload = {
        "source_checkpoint": str(config.source_checkpoint),
        "source_checkpoint_sha256": source_ckpt_sha256,
        "source_checkpoint_epoch": source_ckpt.get("epoch"),
        "device": str(device),
        "amp_enabled": amp_enabled,
        "seed": config.seed,
        "base_pos_weight": base_pos_weight,
        "pos_weight_multiplier": config.pos_weight_multiplier,
        "effective_pos_weight": effective_pos_weight,
        "min_val_accuracy": config.min_val_accuracy,
        "target_recall": config.target_recall,
        "train_class_counts": train_dataset.class_counts(),
        "val_class_counts": val_dataset.class_counts(),
        "config": _serializable_config(config),
    }
    config_path.write_text(
        json.dumps(experiment_config_payload, indent=2), encoding="utf-8"
    )

    threshold_analysis_payload = {
        "best_epoch": best_epoch,
        "selected_threshold": selected_threshold,
        "min_val_accuracy": config.min_val_accuracy,
        "accuracy_constraint_satisfied": constraint_satisfied,
        "target_recall": config.target_recall,
        "target_recall_met": target_recall_met,
        "eligible_threshold_count": int(final_tuning["eligible_count"]),
        "epoch0_loaded_baseline": {
            "val_metrics_default_0_50": epoch0_default,
            "selected_threshold": float(epoch0_tuned["best_threshold"]),
            "accuracy_constraint_satisfied": bool(epoch0_tuned["constraint_satisfied"]),
            "val_metrics_selected": epoch0_tuned["best_metrics"],
        },
        "week1_baseline_reference": week1_val_ref,
        "val_metrics_default_0_50": val_metrics_default,
        "val_metrics_selected": val_metrics_selected,
        "val_per_class_default_0_50": val_per_class_default,
        "val_per_class_selected": val_per_class_selected,
        "class5_error_analysis": class5_error_analysis,
        "all_val_false_negatives": all_val_fn_analysis,
        "threshold_sweep": final_tuning["sweep"],
    }
    threshold_analysis_path.write_text(
        json.dumps(threshold_analysis_payload, indent=2), encoding="utf-8"
    )

    history_payload = {
        "source_checkpoint": str(config.source_checkpoint),
        "source_checkpoint_sha256": source_ckpt_sha256,
        "device": str(device),
        "amp_enabled": amp_enabled,
        "seed": config.seed,
        "base_pos_weight": base_pos_weight,
        "pos_weight_multiplier": config.pos_weight_multiplier,
        "effective_pos_weight": effective_pos_weight,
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
    history_path.write_text(json.dumps(history_payload, indent=2), encoding="utf-8")

    return {
        "output_dir": str(config.output_dir),
        "checkpoint_path": str(best_ckpt_path),
        "history_path": str(history_path),
        "threshold_analysis_path": str(threshold_analysis_path),
        "config_path": str(config_path),
        "source_checkpoint_sha256": source_ckpt_sha256,
        "base_pos_weight": base_pos_weight,
        "pos_weight_multiplier": config.pos_weight_multiplier,
        "effective_pos_weight": effective_pos_weight,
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
        "class5_error_analysis": class5_error_analysis,
        "history": history,
    }


def compare_pos_weight_multipliers(
    multipliers: tuple[float, ...],
    base_config: Week3FinetuneConfig,
) -> dict[str, object]:
    """Run separate fine-tuning experiments per multiplier and promote best val run."""
    if not multipliers:
        raise ValueError("At least one multiplier must be provided.")
    _assert_safe_week3_output_dir(base_config.output_dir, project_root=base_config.project_root)

    runs_root = base_config.output_dir / "runs"
    runs_root.mkdir(parents=True, exist_ok=True)

    candidates: list[dict[str, object]] = []
    best_summary: dict[str, object] | None = None
    best_rank: tuple[int, float, float, float, float] | None = None

    for mult in multipliers:
        slug = f"mult_{str(mult).replace('.', '_')}"
        run_dir = runs_root / slug
        run_cfg = Week3FinetuneConfig(
            project_root=base_config.project_root,
            source_checkpoint=base_config.source_checkpoint,
            week1_history_path=base_config.week1_history_path,
            train_manifest=base_config.train_manifest,
            val_manifest=base_config.val_manifest,
            output_dir=run_dir,
            image_size=base_config.image_size,
            batch_size=base_config.batch_size,
            grad_accum_steps=base_config.grad_accum_steps,
            epochs=base_config.epochs,
            patience=base_config.patience,
            backbone_lr=base_config.backbone_lr,
            head_lr=base_config.head_lr,
            weight_decay=base_config.weight_decay,
            dropout=base_config.dropout,
            pos_weight_multiplier=float(mult),
            min_val_accuracy=base_config.min_val_accuracy,
            target_recall=base_config.target_recall,
            trainable_layers=base_config.trainable_layers,
            seed=base_config.seed,
            num_workers=base_config.num_workers,
            use_amp=base_config.use_amp,
            deterministic=base_config.deterministic,
            device=base_config.device,
        )
        summary = run_week3_finetune(run_cfg)
        m = summary["val_metrics_selected"]
        rank = (
            1 if summary["accuracy_constraint_satisfied"] else 0,
            round(float(m["recall"]), 12),
            round(float(m["precision"]), 12),
            round(float(m["accuracy"]), 12),
            -round(float(summary["best_val_loss"]), 12),
        )
        candidates.append(
            {
                "pos_weight_multiplier": float(mult),
                "base_pos_weight": summary["base_pos_weight"],
                "effective_pos_weight": summary["effective_pos_weight"],
                "run_dir": str(run_dir),
                "best_epoch": summary["best_epoch"],
                "best_val_loss": summary["best_val_loss"],
                "selected_threshold": summary["selected_threshold"],
                "accuracy_constraint_satisfied": summary["accuracy_constraint_satisfied"],
                "target_recall_met": summary["target_recall_met"],
                "val_metrics_selected": m,
                "class5_fn_selected": summary["class5_error_analysis"][
                    "fn_count_at_selected_threshold"
                ],
            }
        )
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_summary = summary

    assert best_summary is not None
    winning_dir = Path(best_summary["output_dir"])
    for fname in (
        WEEK3_CHECKPOINT_NAME,
        WEEK3_HISTORY_NAME,
        WEEK3_THRESHOLD_ANALYSIS_NAME,
        WEEK3_CONFIG_NAME,
    ):
        shutil.copy2(winning_dir / fname, base_config.output_dir / fname)

    comparison_payload = {
        "selected_multiplier": best_summary["pos_weight_multiplier"],
        "selected_run_dir": str(winning_dir),
        "min_val_accuracy": base_config.min_val_accuracy,
        "target_recall": base_config.target_recall,
        "candidates": candidates,
    }
    comp_path = base_config.output_dir / WEEK3_COMPARISON_NAME
    comp_path.write_text(json.dumps(comparison_payload, indent=2), encoding="utf-8")
    return comparison_payload


def evaluate_week3_test(
    checkpoint_path: Path = DEFAULT_WEEK3_OUTPUT_DIR / WEEK3_CHECKPOINT_NAME,
    test_manifest: Path = PROJECT_ROOT / "data" / "processed" / "dagm_1_6" / "test.csv",
    week1_test_eval_path: Path = DEFAULT_WEEK1_TEST_EVAL,
    output_json: Path = DEFAULT_WEEK3_OUTPUT_DIR / WEEK3_TEST_EVAL_NAME,
    project_root: Path = PROJECT_ROOT,
    batch_size: int = 16,
    num_workers: int = 2,
    use_amp: bool = True,
    device_name: str | None = None,
) -> dict[str, object]:
    """Run final held-out evaluation using the validation-selected Week 3 threshold."""
    device = (
        torch.device(device_name)
        if device_name is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    model, ckpt, ckpt_sha256 = load_checkpoint_into_classifier(
        checkpoint_path=checkpoint_path, map_location="cpu"
    )
    model = model.to(device)

    ckpt_cfg = ckpt.get("config", {})
    image_size = int(ckpt_cfg.get("image_size", 224))
    pos_weight_val = float(ckpt.get("pos_weight", 1.0))
    if "best_threshold" not in ckpt:
        raise ValueError(
            f"Checkpoint {checkpoint_path} is missing validation-selected 'best_threshold'."
        )
    selected_threshold = float(ckpt["best_threshold"])

    dataset = DAGMDefectDataset(
        manifest_path=test_manifest,
        project_root=project_root,
        transform=build_transforms(image_size=image_size, is_train=False),
    )
    sources = {str(r["source_split"]) for r in dataset.records}
    if sources != {"Test"}:
        raise ValueError(
            f"Week 3 final test evaluation requires official Test records only; got {sources}"
        )
    allowed = {f"Class{c}" for c in ALLOWED_DAGM_CLASSES}
    bad_classes = {c for c in dataset.dagm_classes if c and c not in allowed}
    if bad_classes:
        raise ValueError(f"Disallowed DAGM classes in test manifest: {sorted(bad_classes)}")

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

    infer_start = time.perf_counter()
    test_loss, probs, labels = evaluate_loader(
        model=model,
        loader=loader,
        criterion=criterion,
        device=device,
        use_amp=use_amp,
    )
    inference_duration_sec = round(time.perf_counter() - infer_start, 3)

    metrics_selected = compute_binary_metrics(labels, probs, threshold=selected_threshold)
    metrics_selected["loss"] = test_loss
    metrics_default = compute_binary_metrics(labels, probs, threshold=0.50)
    metrics_default["loss"] = test_loss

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

    week1_report = _load_optional_json(week1_test_eval_path)
    week1_comparison: dict[str, object] | None = None
    if week1_report is not None and "metrics_at_threshold" in week1_report:
        w1_m = week1_report["metrics_at_threshold"]
        week1_comparison = {
            "week1_report_path": str(week1_test_eval_path),
            "week1_metrics": w1_m,
            "week3_metrics": metrics_selected,
            "deltas_week3_minus_week1": {
                metric: float(metrics_selected[metric]) - float(w1_m[metric])
                for metric in ("accuracy", "precision", "recall", "f1", "f2", "fnr")
            },
            "week1_per_class": week1_report.get("per_class_at_threshold"),
        }

    print(format_metrics_report(metrics_default, title="Week 3 Test @ 0.50"))
    print(format_metrics_report(metrics_selected, title="Week 3 Test @ Selected Val Threshold"))
    if per_class_selected:
        print(format_per_class_report(per_class_selected, title="Week 3 Test Per-Class"))
    print(
        f"Evaluated {len(dataset)} DAGM 2007 surface-defect test images on {device} "
        f"in {inference_duration_sec:.3f}s (threshold={selected_threshold:.2f})."
    )
    print(
        "NOTE: DAGM 2007 is a synthetic surface-defect benchmark, not actual "
        "Weave Perfect Apparel production garment imagery."
    )

    report = {
        "benchmark_disclaimer": (
            "DAGM 2007 is a public synthetic surface-defect benchmark and is not actual "
            "Weave Perfect Apparel production garment imagery."
        ),
        "split": "test",
        "manifest": str(test_manifest),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": ckpt_sha256,
        "checkpoint_epoch": ckpt.get("epoch"),
        "source_week1_checkpoint_sha256": ckpt.get("source_checkpoint_sha256"),
        "pos_weight_multiplier": ckpt.get("pos_weight_multiplier"),
        "effective_pos_weight": pos_weight_val,
        "device": str(device),
        "num_samples": len(dataset),
        "inference_duration_sec": inference_duration_sec,
        "threshold_used": selected_threshold,
        "accuracy_constraint_satisfied_on_val": ckpt.get("accuracy_constraint_satisfied"),
        "metrics_default_0_50": metrics_default,
        "metrics_at_selected_threshold": metrics_selected,
        "per_class_default_0_50": per_class_default,
        "per_class_at_selected_threshold": per_class_selected,
        "false_negatives": fn_analysis,
        "week1_test_comparison": week1_comparison,
    }

    output_json = Path(output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Week 3 recall-focused ResNet50 fine-tuning and evaluation."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    tr = subparsers.add_parser(
        "train", help="Fine-tune from Week 1 checkpoint using train.csv and val.csv only."
    )
    tr.add_argument("--source-checkpoint", type=Path, default=DEFAULT_WEEK1_CHECKPOINT)
    tr.add_argument("--week1-history", type=Path, default=DEFAULT_WEEK1_HISTORY)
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
    tr.add_argument("--output-dir", type=Path, default=DEFAULT_WEEK3_OUTPUT_DIR)
    tr.add_argument("--image-size", type=int, default=224)
    tr.add_argument("--batch-size", type=int, default=16)
    tr.add_argument("--grad-accum-steps", type=int, default=2)
    tr.add_argument("--epochs", type=int, default=12)
    tr.add_argument("--patience", type=int, default=5)
    tr.add_argument("--backbone-lr", type=float, default=2e-5)
    tr.add_argument("--head-lr", type=float, default=1e-4)
    tr.add_argument("--weight-decay", type=float, default=1e-4)
    tr.add_argument("--dropout", type=float, default=0.3)
    tr.add_argument("--pos-weight-multiplier", type=float, default=1.0)
    tr.add_argument(
        "--compare-multipliers",
        type=float,
        nargs="+",
        default=None,
        help="Optional list of multipliers (e.g., 1.0 1.5) to compare on val.csv.",
    )
    tr.add_argument("--min-val-accuracy", type=float, default=0.92)
    tr.add_argument("--target-recall", type=float, default=0.91)
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--num-workers", type=int, default=2)
    tr.add_argument("--no-amp", action="store_true")

    ev = subparsers.add_parser(
        "evaluate",
        help="Final held-out test evaluation using the validation-selected Week 3 threshold.",
    )
    ev.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_WEEK3_OUTPUT_DIR / WEEK3_CHECKPOINT_NAME,
    )
    ev.add_argument(
        "--test-manifest",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "dagm_1_6" / "test.csv",
    )
    ev.add_argument("--week1-test-eval", type=Path, default=DEFAULT_WEEK1_TEST_EVAL)
    ev.add_argument(
        "--output-json",
        type=Path,
        default=DEFAULT_WEEK3_OUTPUT_DIR / WEEK3_TEST_EVAL_NAME,
    )
    ev.add_argument("--batch-size", type=int, default=16)
    ev.add_argument("--num-workers", type=int, default=2)
    ev.add_argument("--no-amp", action="store_true")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.command == "train":
        cfg = Week3FinetuneConfig(
            source_checkpoint=args.source_checkpoint,
            week1_history_path=args.week1_history,
            train_manifest=args.train_manifest,
            val_manifest=args.val_manifest,
            output_dir=args.output_dir,
            image_size=args.image_size,
            batch_size=args.batch_size,
            grad_accum_steps=args.grad_accum_steps,
            epochs=args.epochs,
            patience=args.patience,
            backbone_lr=args.backbone_lr,
            head_lr=args.head_lr,
            weight_decay=args.weight_decay,
            dropout=args.dropout,
            pos_weight_multiplier=args.pos_weight_multiplier,
            min_val_accuracy=args.min_val_accuracy,
            target_recall=args.target_recall,
            seed=args.seed,
            num_workers=args.num_workers,
            use_amp=not args.no_amp,
        )
        if args.compare_multipliers:
            compare_pos_weight_multipliers(tuple(args.compare_multipliers), cfg)
        else:
            run_week3_finetune(cfg)
    elif args.command == "evaluate":
        evaluate_week3_test(
            checkpoint_path=args.checkpoint,
            test_manifest=args.test_manifest,
            week1_test_eval_path=args.week1_test_eval,
            output_json=args.output_json,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            use_amp=not args.no_amp,
        )


if __name__ == "__main__":
    main()
