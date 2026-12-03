"""Standalone evaluation script for saved ResNet50 checkpoints."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.dataset import DAGMDefectDataset, build_transforms
from src.data.prepare_dataset import PROJECT_ROOT
from src.models.resnet50 import build_resnet50_classifier
from src.training.metrics import (
    compute_binary_metrics,
    compute_per_class_metrics,
    format_metrics_report,
    format_per_class_report,
)
from src.training.train import evaluate_loader

SPLIT_MANIFESTS = {
    "val": PROJECT_ROOT / "data" / "processed" / "val.csv",
    "test": PROJECT_ROOT / "data" / "processed" / "test.csv",
}


def evaluate_checkpoint(
    checkpoint_path: Path,
    split: str = "val",
    manifest_path: Path | None = None,
    project_root: Path = PROJECT_ROOT,
    threshold: float | None = None,
    batch_size: int = 16,
    num_workers: int = 2,
    use_amp: bool = True,
    device_name: str | None = None,
    output_json: Path | None = None,
) -> dict[str, object]:
    """Evaluate a trained checkpoint on ``val`` (default) or explicitly ``test``."""
    if split not in SPLIT_MANIFESTS:
        raise ValueError(f"Unsupported split {split!r}; expected one of {tuple(SPLIT_MANIFESTS)}")

    resolved_manifest = Path(manifest_path) if manifest_path is not None else SPLIT_MANIFESTS[split]
    if split != "test" and resolved_manifest.name.lower() == "test.csv":
        raise ValueError("Refusing to load test.csv unless --split test is explicitly specified.")

    if device_name is not None:
        device = torch.device(device_name)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(Path(checkpoint_path), map_location=device, weights_only=False)
    ckpt_cfg = ckpt.get("config", {})
    image_size = int(ckpt_cfg.get("image_size", 224))
    dropout = float(ckpt_cfg.get("dropout", 0.3))
    pos_weight_val = float(ckpt.get("pos_weight", 1.0))

    model = build_resnet50_classifier(pretrained=False, dropout=dropout).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    dataset = DAGMDefectDataset(
        manifest_path=resolved_manifest,
        project_root=project_root,
        transform=build_transforms(image_size=image_size, is_train=False),
    )
    if split != "test" and any(str(r["source_split"]) == "Test" for r in dataset.records):
        raise ValueError(
            "Refusing to evaluate official Test records unless --split test is explicitly specified."
        )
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
    loss, probs, labels = evaluate_loader(
        model=model,
        loader=loader,
        criterion=criterion,
        device=device,
        use_amp=use_amp,
    )
    inference_duration_sec = round(time.perf_counter() - infer_start, 3)

    used_threshold = (
        float(threshold) if threshold is not None else float(ckpt.get("best_threshold", 0.5))
    )
    metrics_tuned = compute_binary_metrics(labels, probs, threshold=used_threshold)
    metrics_tuned["loss"] = loss

    metrics_default = compute_binary_metrics(labels, probs, threshold=0.5)
    metrics_default["loss"] = loss

    per_class_default = compute_per_class_metrics(
        labels, probs, dataset.dagm_classes, threshold=0.5
    )
    per_class_tuned = compute_per_class_metrics(
        labels, probs, dataset.dagm_classes, threshold=used_threshold
    )

    print(format_metrics_report(metrics_default, title=f"{split.upper()} @ 0.50"))
    print(format_metrics_report(metrics_tuned, title=f"{split.upper()} @ Tuned Threshold"))
    if per_class_tuned:
        print(
            format_per_class_report(
                per_class_tuned, title=f"{split.upper()} Per-Class @ Tuned Threshold"
            )
        )
    print(
        f"Evaluated {len(dataset)} samples on {device} in {inference_duration_sec:.3f}s "
        f"(checkpoint epoch={ckpt.get('epoch')}, threshold={used_threshold:.2f})."
    )

    report = {
        "split": split,
        "manifest": str(resolved_manifest),
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": ckpt.get("epoch"),
        "device": str(device),
        "num_samples": len(dataset),
        "inference_duration_sec": inference_duration_sec,
        "threshold_used": used_threshold,
        "metrics_default_0_50": metrics_default,
        "metrics_at_threshold": metrics_tuned,
        "per_class_default_0_50": per_class_default,
        "per_class_at_threshold": per_class_tuned,
    }
    if output_json is not None:
        output_json = Path(output_json)
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate saved ResNet50 checkpoint on val (default) or test (--split test)."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "checkpoints" / "best_resnet50.pt",
    )
    parser.add_argument(
        "--split",
        choices=("val", "test"),
        default="val",
        help="Evaluation split. Official test set requires explicit '--split test'.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional explicit manifest CSV path (e.g., data/processed/dagm_1_6/test.csv).",
    )
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        split=args.split,
        manifest_path=args.manifest,
        threshold=args.threshold,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_amp=not args.no_amp,
        output_json=args.output_json,
    )


if __name__ == "__main__":
    main()
