"""MobileNetV3-Small binary defect classifier and FP16 export utilities."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
from torchvision.ops.misc import SqueezeExcitation

from src.data.dataset import (
    DAGMDefectDataset,
    IMAGENET_MEAN,
    IMAGENET_STD,
    build_transforms,
)
from src.data.prepare_dataset import PROJECT_ROOT
from src.models.resnet50 import (
    DEFAULT_TORCH_HOME,
    compute_file_sha256,
    configure_torch_home,
    set_stage_eval_modes,
)
from src.training.metrics import compute_binary_metrics

MOBILENET_ARCH = "mobilenet_v3_small"
DEFAULT_MOBILENET_OUTPUT_DIR = PROJECT_ROOT / "checkpoints" / "mobilenetv3_small"
DEFAULT_MOBILENET_CHECKPOINT = DEFAULT_MOBILENET_OUTPUT_DIR / "best_mobilenetv3_small.pt"
DEFAULT_MOBILENET_FP32_WEIGHTS = (
    DEFAULT_MOBILENET_OUTPUT_DIR / "mobilenetv3_small_fp32_weights.pt"
)
DEFAULT_MOBILENET_FP32_META = (
    DEFAULT_MOBILENET_OUTPUT_DIR / "mobilenetv3_small_fp32_metadata.json"
)
DEFAULT_MOBILENET_FP16_WEIGHTS = (
    DEFAULT_MOBILENET_OUTPUT_DIR / "mobilenetv3_small_fp16_weights.pt"
)
DEFAULT_MOBILENET_FP16_META = (
    DEFAULT_MOBILENET_OUTPUT_DIR / "mobilenetv3_small_fp16_metadata.json"
)
DEFAULT_MOBILENET_SELECTIVE_WEIGHTS = (
    DEFAULT_MOBILENET_OUTPUT_DIR / "mobilenetv3_small_selective_fp32_weights.pt"
)
DEFAULT_MOBILENET_SELECTIVE_META = (
    DEFAULT_MOBILENET_OUTPUT_DIR / "mobilenetv3_small_selective_fp32_metadata.json"
)
SELECTIVE_FP32_ROLES = ("batchnorm", "depthwise_conv")
SELECTIVE_FP16_ROLES = ("pointwise_std_conv", "squeeze_excitation", "classifier")
TEN_MB_DECIMAL_BYTES = 10_000_000
TEN_MIB_BINARY_BYTES = 10 * 1024 * 1024


def assert_safe_mobilenet_output_dir(
    output_dir: str | Path,
    project_root: str | Path = PROJECT_ROOT,
) -> Path:
    """Restrict MobileNetV3-Small outputs exclusively to ``checkpoints/mobilenetv3_small/``."""
    resolved = Path(output_dir).resolve()
    allowed_root = (Path(project_root) / "checkpoints" / "mobilenetv3_small").resolve()
    protected_resnet_dirs = (
        (Path(project_root) / "checkpoints").resolve(),
        (Path(project_root) / "checkpoints" / "dagm_1_6").resolve(),
        (Path(project_root) / "checkpoints" / "week3_recall").resolve(),
    )
    if resolved == protected_resnet_dirs[0] or any(
        resolved.is_relative_to(p) for p in protected_resnet_dirs[1:]
    ):
        raise ValueError(
            f"Refusing to write MobileNet artifacts into protected ResNet50 directory: {resolved}"
        )
    if not resolved.is_relative_to(allowed_root):
        raise ValueError(
            f"MobileNet artifacts must reside inside {allowed_root}; got {resolved}"
        )
    return resolved


def build_mobilenetv3_small_classifier(
    pretrained: bool = True,
    dropout: float = 0.2,
    weights_path: str | Path | None = None,
    torch_home: str | Path = DEFAULT_TORCH_HOME,
) -> nn.Module:
    """Build a MobileNetV3-Small binary classifier outputting a single logit ``[B, 1]``."""
    if not (0.0 <= dropout < 1.0):
        raise ValueError(f"dropout must be in [0, 1), got {dropout}")

    if weights_path is not None:
        model = mobilenet_v3_small(weights=None)
        state_dict = torch.load(Path(weights_path), map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict)
    elif pretrained:
        configure_torch_home(torch_home)
        model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    else:
        model = mobilenet_v3_small(weights=None)

    in_features = model.classifier[3].in_features
    model.classifier[2] = nn.Dropout(p=dropout, inplace=True)
    model.classifier[3] = nn.Linear(in_features, 1)
    return model


def freeze_mobilenet_backbone(model: nn.Module) -> None:
    """Freeze all MobileNetV3 feature blocks while keeping ``classifier`` trainable."""
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith("classifier.")


def unfreeze_mobilenet_tail(model: nn.Module, from_block: int = 9) -> None:
    """Unfreeze final MobileNetV3 feature blocks ``features[from_block:]`` and ``classifier``."""
    if not hasattr(model, "features"):
        raise ValueError("Expected MobileNetV3 model with 'features' Sequential.")
    num_blocks = len(model.features)
    if from_block < 0 or from_block > num_blocks:
        raise ValueError(
            f"from_block must be between 0 and {num_blocks}, got {from_block}"
        )
    allowed_prefixes: tuple[str, ...] = ("classifier.",) + tuple(
        f"features.{idx}." for idx in range(from_block, num_blocks)
    )
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith(allowed_prefixes)


def get_mobilenet_parameter_groups(
    model: nn.Module,
    backbone_lr: float,
    head_lr: float,
) -> list[dict[str, object]]:
    """Build differential LR parameter groups for MobileNet features vs classifier."""
    backbone_params = [
        p
        for name, p in model.named_parameters()
        if p.requires_grad and name.startswith("features.")
    ]
    head_params = [
        p
        for name, p in model.named_parameters()
        if p.requires_grad and name.startswith("classifier.")
    ]

    groups: list[dict[str, object]] = []
    if backbone_params:
        groups.append({"params": backbone_params, "lr": backbone_lr, "name": "backbone"})
    if head_params:
        groups.append({"params": head_params, "lr": head_lr, "name": "classifier"})
    if not groups:
        raise ValueError("No trainable parameters found in MobileNetV3 model.")
    return groups


def _extract_state_dict(
    raw_obj: object,
    ckpt_path: Path,
) -> tuple[dict[str, torch.Tensor], dict[str, object]]:
    if not isinstance(raw_obj, dict):
        raise ValueError(f"Invalid checkpoint object in {ckpt_path}: expected dict.")
    if "model_state_dict" in raw_obj:
        sd = raw_obj["model_state_dict"]
        meta = raw_obj
    elif "classifier.3.weight" in raw_obj or "fc.1.weight" in raw_obj:
        sd = raw_obj
        meta = {}
    else:
        raise ValueError(
            f"Invalid checkpoint format in {ckpt_path}: missing 'model_state_dict'."
        )
    if not isinstance(sd, dict):
        raise ValueError(f"Invalid state_dict type in {ckpt_path}: expected dict.")
    return sd, meta


def load_mobilenet_checkpoint(
    checkpoint_path: str | Path,
    dropout: float = 0.2,
    map_location: str | torch.device = "cpu",
    weights_only: bool = False,
) -> tuple[nn.Module, dict[str, object], str]:
    """Strictly load a MobileNetV3-Small binary checkpoint or weights-only state dict."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"MobileNetV3 checkpoint not found: {ckpt_path}")

    ckpt_sha256 = compute_file_sha256(ckpt_path)
    raw = torch.load(ckpt_path, map_location=map_location, weights_only=weights_only)
    state_dict, ckpt_meta = _extract_state_dict(raw, ckpt_path)

    arch = ckpt_meta.get("architecture")
    if arch is not None and str(arch) != MOBILENET_ARCH:
        raise ValueError(
            f"Incompatible checkpoint architecture in {ckpt_path}: "
            f"got {arch!r}, expected {MOBILENET_ARCH!r}."
        )
    if "fc.1.weight" in state_dict:
        raise ValueError(
            f"Refusing to load non-MobileNet (ResNet) checkpoint {ckpt_path}."
        )

    for required_key in ("classifier.3.weight", "classifier.3.bias"):
        if required_key not in state_dict:
            raise ValueError(
                f"Checkpoint {ckpt_path} is missing MobileNet binary head key {required_key!r}."
            )

    head_weight = state_dict["classifier.3.weight"]
    head_bias = state_dict["classifier.3.bias"]
    if tuple(head_weight.shape) != (1, 1024) or tuple(head_bias.shape) != (1,):
        raise ValueError(
            f"Incompatible MobileNetV3 binary head shape in {ckpt_path}: "
            f"classifier.3.weight={tuple(head_weight.shape)}, "
            f"classifier.3.bias={tuple(head_bias.shape)}; expected (1, 1024) and (1,)."
        )

    ckpt_cfg = ckpt_meta.get("config", {})
    resolved_dropout = (
        float(ckpt_cfg.get("dropout", dropout))
        if isinstance(ckpt_cfg, dict)
        else float(dropout)
    )
    model = build_mobilenetv3_small_classifier(pretrained=False, dropout=resolved_dropout)
    if head_weight.dtype == torch.float16:
        model = model.half()

    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            f"Failed strict MobileNetV3 state_dict compatibility check for {ckpt_path}: {exc}"
        ) from exc

    restored_weight = model.classifier[3].weight.detach().cpu()
    restored_bias = model.classifier[3].bias.detach().cpu()
    if not torch.equal(restored_weight, head_weight.detach().cpu()) or not torch.equal(
        restored_bias, head_bias.detach().cpu()
    ):
        raise RuntimeError(
            f"MobileNetV3 binary classification head restoration mismatch for {ckpt_path}."
        )

    return model, ckpt_meta, ckpt_sha256


def _load_validation_parity_batch(
    val_manifest: Path,
    project_root: Path,
    image_size: int,
    max_samples: int = 16,
) -> tuple[torch.Tensor, list[str]]:
    if Path(val_manifest).name.lower() == "test.csv":
        raise ValueError(
            f"Export parity verification must never load test.csv ({val_manifest})."
        )
    val_ds = DAGMDefectDataset(
        manifest_path=val_manifest,
        project_root=project_root,
        transform=build_transforms(image_size=image_size, is_train=False),
    )
    sources = {str(r["source_split"]) for r in val_ds.records}
    if "Test" in sources:
        raise ValueError(f"Parity validation manifest contains Test records: {sources}")

    sample_count = min(max_samples, len(val_ds))
    if sample_count == 0:
        raise ValueError(f"Validation manifest {val_manifest} has zero samples.")

    # Evenly sample across the manifest so multiple DAGM classes are covered.
    indices = np.linspace(0, len(val_ds) - 1, num=sample_count, dtype=int).tolist()
    subset = Subset(val_ds, indices)
    loader = DataLoader(subset, batch_size=sample_count, shuffle=False, num_workers=0)
    images, _ = next(iter(loader))
    sample_ids = [str(val_ds.records[i]["sample_id"]) for i in indices]
    return images, sample_ids


@torch.inference_mode()
def export_mobilenet_fp16(
    checkpoint_path: str | Path = DEFAULT_MOBILENET_CHECKPOINT,
    export_weights_path: str | Path = DEFAULT_MOBILENET_FP16_WEIGHTS,
    metadata_json_path: str | Path = DEFAULT_MOBILENET_FP16_META,
    val_manifest: str | Path | None = PROJECT_ROOT / "data" / "processed" / "dagm_1_6" / "val.csv",
    project_root: str | Path = PROJECT_ROOT,
    parity_batch: torch.Tensor | None = None,
    parity_max_samples: int = 16,
    max_prob_diff_tolerance: float = 0.02,
    use_amp: bool | None = None,
    device_name: str | None = None,
) -> dict[str, object]:
    """Export MobileNetV3-Small checkpoint as weights-only FP16 state_dict + metadata + parity check."""
    ckpt_path = Path(checkpoint_path).resolve()
    weights_out = Path(export_weights_path).resolve()
    meta_out = Path(metadata_json_path).resolve()
    proj_root = Path(project_root).resolve()

    # Protect ResNet50 artifacts and restrict export writes to mobilenetv3_small/.
    for protected_dir in (
        (proj_root / "checkpoints" / "dagm_1_6").resolve(),
        (proj_root / "checkpoints" / "week3_recall").resolve(),
    ):
        if ckpt_path.is_relative_to(protected_dir):
            raise ValueError(
                f"Refusing to export protected ResNet50 checkpoint: {ckpt_path}"
            )
    if ckpt_path.parent == (proj_root / "checkpoints").resolve():
        raise ValueError(
            f"Refusing to export Week 1 root ResNet50 checkpoint: {ckpt_path}"
        )
    assert_safe_mobilenet_output_dir(weights_out.parent, project_root=proj_root)
    assert_safe_mobilenet_output_dir(meta_out.parent, project_root=proj_root)

    fp32_model, ckpt_meta, src_sha256 = load_mobilenet_checkpoint(
        ckpt_path, map_location="cpu", weights_only=False
    )
    if not ckpt_meta:
        raise ValueError(
            f"Source checkpoint {ckpt_path} must be a full MobileNetV3 training checkpoint with metadata."
        )

    ckpt_cfg = ckpt_meta.get("config", {})
    image_size = int(ckpt_cfg.get("image_size", 224)) if isinstance(ckpt_cfg, dict) else 224
    dropout = float(ckpt_cfg.get("dropout", 0.2)) if isinstance(ckpt_cfg, dict) else 0.2
    selected_threshold = float(ckpt_meta.get("best_threshold", 0.50))

    fp16_state_dict = {
        key: (
            tensor.detach().cpu().half()
            if tensor.is_floating_point()
            else tensor.detach().cpu().clone()
        )
        for key, tensor in fp32_model.state_dict().items()
    }

    weights_out.parent.mkdir(parents=True, exist_ok=True)
    meta_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(fp16_state_dict, weights_out)

    artifact_size_bytes = weights_out.stat().st_size
    artifact_size_mb_decimal = round(artifact_size_bytes / 1_000_000.0, 4)
    artifact_size_mib = round(artifact_size_bytes / float(1024 ** 2), 4)
    below_10mb_decimal = artifact_size_bytes < TEN_MB_DECIMAL_BYTES
    below_10mb_binary = artifact_size_bytes < TEN_MIB_BINARY_BYTES
    export_sha256 = compute_file_sha256(weights_out)

    # Strict reload verification directly from saved weights-only FP16 file.
    reloaded_sd = torch.load(weights_out, map_location="cpu", weights_only=True)
    fp16_model = build_mobilenetv3_small_classifier(pretrained=False, dropout=dropout).half()
    fp16_model.load_state_dict(reloaded_sd, strict=True)

    device = (
        torch.device(device_name)
        if device_name is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    cfg_amp = bool(ckpt_cfg.get("use_amp", True)) if isinstance(ckpt_cfg, dict) else True
    amp_enabled = bool((cfg_amp if use_amp is None else use_amp) and device.type == "cuda")

    fp32_model = fp32_model.to(device).eval()
    if device.type == "cuda":
        fp16_eval_model = fp16_model.to(device).eval()
        fp16_input_dtype = torch.float16
        fp16_compute_mode = "cuda_fp16"
    else:
        # On CPU, evaluate strictly-loaded FP16 weights in FP32 compute to avoid
        # noisy pure-FP16 CPU activation/BatchNorm emulation drift.
        fp16_eval_model = fp16_model.float().to(device).eval()
        fp16_input_dtype = torch.float32
        fp16_compute_mode = "cpu_fp32_from_fp16_weights"
    fp32_compute_mode = "cuda_amp" if amp_enabled else f"{device.type}_fp32"

    if parity_batch is not None:
        batch_images = parity_batch
        sample_ids = [f"tensor_{i}" for i in range(int(batch_images.size(0)))]
        parity_source = "in_memory_tensor"
    elif val_manifest is not None:
        batch_images, sample_ids = _load_validation_parity_batch(
            val_manifest=Path(val_manifest),
            project_root=proj_root,
            image_size=image_size,
            max_samples=parity_max_samples,
        )
        parity_source = str(val_manifest)
    else:
        raise ValueError("Either parity_batch or val_manifest must be provided for parity verification.")

    with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
        logits_fp32 = fp32_model(batch_images.to(device, dtype=torch.float32)).float().cpu()
    logits_fp16 = fp16_eval_model(batch_images.to(device, dtype=fp16_input_dtype)).float().cpu()
    probs_fp32 = torch.sigmoid(logits_fp32).squeeze(1).numpy()
    probs_fp16 = torch.sigmoid(logits_fp16).squeeze(1).numpy()

    logit_diffs = torch.abs(logits_fp32 - logits_fp16)
    max_abs_logit_diff = float(torch.max(logit_diffs).item())
    mean_abs_logit_diff = float(torch.mean(logit_diffs).item())
    max_abs_prob_diff = float(np.max(np.abs(probs_fp32 - probs_fp16)))
    mean_abs_prob_diff = float(np.mean(np.abs(probs_fp32 - probs_fp16)))
    preds_fp32 = probs_fp32 >= selected_threshold
    preds_fp16 = probs_fp16 >= selected_threshold
    decision_agreement = float(np.mean(preds_fp32 == preds_fp16))
    parity_passed = bool(max_abs_prob_diff <= max_prob_diff_tolerance)

    metadata: dict[str, object] = {
        "architecture": MOBILENET_ARCH,
        "task": "binary_defect_classification",
        "num_outputs": 1,
        "output_activation": "sigmoid",
        "export_format": "pytorch_weights_only_fp16_state_dict",
        "dtype": "float16",
        "input_shape": [1, 3, image_size, image_size],
        "normalization": {
            "mean": list(IMAGENET_MEAN),
            "std": list(IMAGENET_STD),
        },
        "selected_threshold": selected_threshold,
        "checkpoint_provenance": {
            "source_checkpoint": str(ckpt_path),
            "source_checkpoint_sha256": src_sha256,
            "best_epoch": ckpt_meta.get("epoch"),
            "best_val_loss": ckpt_meta.get("best_val_loss"),
            "accuracy_constraint_satisfied": ckpt_meta.get("accuracy_constraint_satisfied"),
            "target_recall_met": ckpt_meta.get("target_recall_met"),
            "pos_weight": ckpt_meta.get("pos_weight"),
            "train_manifest": ckpt_cfg.get("train_manifest") if isinstance(ckpt_cfg, dict) else None,
            "val_manifest": ckpt_cfg.get("val_manifest") if isinstance(ckpt_cfg, dict) else None,
        },
        "artifact": {
            "weights_path": str(weights_out),
            "weights_sha256": export_sha256,
            "size_bytes": artifact_size_bytes,
            "size_mb_decimal": artifact_size_mb_decimal,
            "size_mib_binary": artifact_size_mib,
            "below_10mb_decimal": below_10mb_decimal,
            "below_10mib_binary": below_10mb_binary,
            "below_10mb_portal_limit": below_10mb_decimal and below_10mb_binary,
        },
        "parity_verification": {
            "strict_load_verified": True,
            "device": str(device),
            "fp32_compute_mode": fp32_compute_mode,
            "fp16_compute_mode": fp16_compute_mode,
            "source": parity_source,
            "num_samples": len(sample_ids),
            "sample_ids": sample_ids,
            "max_abs_logit_diff": max_abs_logit_diff,
            "mean_abs_logit_diff": mean_abs_logit_diff,
            "max_abs_prob_diff": max_abs_prob_diff,
            "mean_abs_prob_diff": mean_abs_prob_diff,
            "decision_agreement_at_threshold": decision_agreement,
            "tolerance_max_abs_prob_diff": max_prob_diff_tolerance,
            "passed": parity_passed,
        },
        "production_readiness_disclaimer": (
            "Passing weights-only FP16 file-size (<10 MB) and FP32/FP16 inference parity "
            "checks verifies technical export integrity on proxy benchmark inputs only. It "
            "does NOT establish real-garment accuracy or production readiness for Weave "
            "Perfect Apparel."
        ),
    }
    meta_out.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def classify_mobilenet_state_dict_roles(model: nn.Module) -> dict[str, str]:
    """Map every ``state_dict`` tensor key to its architectural role."""
    se_prefixes = {
        name
        for name, mod in model.named_modules()
        if isinstance(mod, SqueezeExcitation)
    }
    dw_prefixes = set()
    bn_prefixes = set()
    conv_prefixes = set()

    for mod_name, mod in model.named_modules():
        if isinstance(mod, nn.Conv2d):
            if mod.groups > 1 and mod.groups == mod.in_channels:
                dw_prefixes.add(mod_name)
            elif not any(mod_name.startswith(p + ".") for p in se_prefixes):
                conv_prefixes.add(mod_name)
        elif isinstance(mod, nn.BatchNorm2d):
            bn_prefixes.add(mod_name)

    roles: dict[str, str] = {}
    for key in model.state_dict():
        if key.startswith("classifier."):
            roles[key] = "classifier"
        elif any(key.startswith(p + ".") for p in se_prefixes):
            roles[key] = "squeeze_excitation"
        elif any(key.startswith(p + ".") for p in dw_prefixes):
            roles[key] = "depthwise_conv"
        elif any(key.startswith(p + ".") for p in bn_prefixes):
            roles[key] = "batchnorm"
        elif any(key.startswith(p + ".") for p in conv_prefixes):
            roles[key] = "pointwise_std_conv"
        else:
            raise ValueError(f"Unclassified MobileNetV3 state_dict tensor key: {key!r}")
    return roles


def apply_selective_module_dtypes(model: nn.Module) -> nn.Module:
    """Assign per-module dtypes without calling ``.half()`` on the whole model.

    Preserves ``BatchNorm2d`` and depthwise ``Conv2d`` modules in ``float32``,
    while storing pointwise/standard ``Conv2d``, ``SqueezeExcitation``, and
    ``Linear`` classifier modules in ``float16``.
    """
    for mod in model.modules():
        if isinstance(mod, nn.BatchNorm2d):
            mod.float()
        elif isinstance(mod, nn.Conv2d) and mod.groups > 1 and mod.groups == mod.in_channels:
            mod.float()
        elif isinstance(mod, (nn.Conv2d, nn.Linear)):
            mod.half()
    return model


def verify_selective_module_dtypes(model: nn.Module) -> dict[str, dict[str, object]]:
    """Verify preserved FP32 and FP16 per-module dtypes and return role inventory."""
    roles = classify_mobilenet_state_dict_roles(model)
    sd = model.state_dict()
    summary: dict[str, dict[str, object]] = {}

    for key, tensor in sd.items():
        role = roles[key]
        bucket = summary.setdefault(
            role,
            {"tensors": 0, "elements": 0, "tensor_bytes": 0, "floating_dtype": None},
        )
        bucket["tensors"] = int(bucket["tensors"]) + 1
        bucket["elements"] = int(bucket["elements"]) + int(tensor.numel())
        bucket["tensor_bytes"] = int(bucket["tensor_bytes"]) + int(
            tensor.numel() * tensor.element_size()
        )
        if not tensor.is_floating_point():
            if tensor.dtype != torch.int64:
                raise RuntimeError(
                    f"Unexpected integer buffer dtype for {key!r}: {tensor.dtype}"
                )
            continue

        expected_dtype = (
            torch.float32 if role in SELECTIVE_FP32_ROLES else torch.float16
        )
        if tensor.dtype != expected_dtype:
            raise RuntimeError(
                f"Selective dtype violation on {key!r} (role={role}): "
                f"expected {expected_dtype}, got {tensor.dtype}."
            )
        bucket["floating_dtype"] = str(expected_dtype).replace("torch.", "")

    for mod_name, mod in model.named_modules():
        if isinstance(mod, nn.BatchNorm2d):
            if mod.weight is not None and mod.weight.dtype != torch.float32:
                raise RuntimeError(f"BatchNorm2d {mod_name} weight converted to {mod.weight.dtype}")
            if mod.running_var is not None and mod.running_var.dtype != torch.float32:
                raise RuntimeError(
                    f"BatchNorm2d {mod_name} running_var converted to {mod.running_var.dtype}"
                )
        elif isinstance(mod, nn.Conv2d) and mod.groups > 1 and mod.groups == mod.in_channels:
            if mod.weight.dtype != torch.float32:
                raise RuntimeError(
                    f"Depthwise Conv2d {mod_name} weight converted to {mod.weight.dtype}"
                )
        elif isinstance(mod, (nn.Conv2d, nn.Linear)):
            if mod.weight.dtype != torch.float16:
                raise RuntimeError(
                    f"Module {mod_name} weight expected float16, got {mod.weight.dtype}"
                )
    return summary


def load_mobilenet_selective_checkpoint(
    weights_path: str | Path,
    dropout: float = 0.2,
    map_location: str | torch.device = "cpu",
) -> tuple[nn.Module, dict[str, dict[str, object]], str]:
    """Strictly load a selective-FP32 MobileNetV3-Small weights-only state dictionary."""
    ckpt_path = Path(weights_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Selective MobileNetV3 weights file not found: {ckpt_path}")

    weights_sha256 = compute_file_sha256(ckpt_path)
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid selective weights format in {ckpt_path}: expected dict.")
    if "model_state_dict" in raw:
        raise ValueError(
            f"Expected weights-only state_dict in {ckpt_path}; found wrapped checkpoint dict."
        )
    if "fc.1.weight" in raw:
        raise ValueError(f"Refusing to load non-MobileNet (ResNet) weights: {ckpt_path}")

    for required_key in ("classifier.3.weight", "classifier.3.bias"):
        if required_key not in raw:
            raise ValueError(
                f"Selective MobileNetV3 weights {ckpt_path} missing {required_key!r}."
            )
    if tuple(raw["classifier.3.weight"].shape) != (1, 1024) or tuple(
        raw["classifier.3.bias"].shape
    ) != (1,):
        raise ValueError(
            f"Incompatible binary head shapes in {ckpt_path}: "
            f"{tuple(raw['classifier.3.weight'].shape)} / {tuple(raw['classifier.3.bias'].shape)}"
        )

    model = build_mobilenetv3_small_classifier(pretrained=False, dropout=dropout)
    apply_selective_module_dtypes(model)
    roles = classify_mobilenet_state_dict_roles(model)
    expected_sd = model.state_dict()

    missing_keys = set(expected_sd) - set(raw)
    extra_keys = set(raw) - set(expected_sd)
    if missing_keys or extra_keys:
        raise ValueError(
            f"State_dict key mismatch in {ckpt_path}: "
            f"missing={sorted(missing_keys)[:5]}, unexpected={sorted(extra_keys)[:5]}"
        )

    for key, exp_tensor in expected_sd.items():
        got_tensor = raw[key]
        if tuple(got_tensor.shape) != tuple(exp_tensor.shape):
            raise ValueError(
                f"Shape mismatch on {key!r}: expected {tuple(exp_tensor.shape)}, "
                f"got {tuple(got_tensor.shape)}"
            )
        if got_tensor.dtype != exp_tensor.dtype:
            raise ValueError(
                f"Dtype mismatch on {key!r} (role={roles[key]}): "
                f"expected {exp_tensor.dtype}, got {got_tensor.dtype}"
            )

    model.load_state_dict(raw, strict=True)
    role_inventory = verify_selective_module_dtypes(model)

    for verify_key in ("classifier.3.weight", "classifier.3.bias"):
        if not torch.equal(model.state_dict()[verify_key].cpu(), raw[verify_key].cpu()):
            raise RuntimeError(f"Tensor restoration mismatch on {verify_key!r}")

    target_device = torch.device(map_location)
    if target_device.type != "cpu":
        model = model.to(target_device)
        verify_selective_module_dtypes(model)

    return model, role_inventory, weights_sha256


def prepare_selective_cpu_fallback_model(selective_model: nn.Module) -> nn.Module:
    """Build an isolated FP32 CPU fallback copy without mutating ``selective_model``."""
    verify_selective_module_dtypes(selective_model)
    cpu_model = copy.deepcopy(selective_model).float().cpu().eval()
    verify_selective_module_dtypes(selective_model)
    return cpu_model


@torch.inference_mode()
def run_selective_inference(
    selective_model: nn.Module,
    images: torch.Tensor,
    device_name: str | torch.device = "cpu",
) -> tuple[torch.Tensor, str]:
    """Run CUDA AMP or documented CPU FP32 fallback without mutating preserved FP32 dtypes."""
    verify_selective_module_dtypes(selective_model)
    device = torch.device(device_name)
    selective_model.eval()

    if device.type == "cuda":
        selective_model.to(device)
        with torch.amp.autocast("cuda", enabled=True):
            logits = selective_model(images.to(device, dtype=torch.float32)).float().cpu()
        verify_selective_module_dtypes(selective_model)
        return logits, "cuda_amp_selective_fp32"

    cpu_fallback = prepare_selective_cpu_fallback_model(selective_model)
    logits = cpu_fallback(images.to("cpu", dtype=torch.float32)).float().cpu()
    verify_selective_module_dtypes(selective_model)
    return logits, "cpu_fp32_from_selective_weights"


def _compute_parity_summary(
    logits_ref: torch.Tensor,
    logits_cand: torch.Tensor,
    y_true: np.ndarray,
    sample_ids: list[str],
    threshold: float,
    tolerance: float,
    ref_mode: str,
    cand_mode: str,
) -> dict[str, object]:
    pa = torch.sigmoid(logits_ref).squeeze(1).numpy()
    pb = torch.sigmoid(logits_cand).squeeze(1).numpy()
    ldiff = torch.abs(logits_ref.squeeze(1) - logits_cand.squeeze(1)).numpy()
    pdiff = np.abs(pa - pb)

    preds_a = pa >= threshold
    preds_b = pb >= threshold
    agreement = float(np.mean(preds_a == preds_b))

    exceed_samples = [
        {
            "sample_id": sample_ids[i],
            "p_ref": float(pa[i]),
            "p_cand": float(pb[i]),
            "abs_prob_diff": float(pdiff[i]),
            "abs_logit_diff": float(ldiff[i]),
            "label_flipped": bool(preds_a[i] != preds_b[i]),
        }
        for i in range(len(sample_ids))
        if float(pdiff[i]) > tolerance
    ]
    exceed_samples.sort(key=lambda item: item["abs_prob_diff"], reverse=True)

    flip_samples = [
        {
            "sample_id": sample_ids[i],
            "true_label": int(y_true[i]),
            "p_ref": float(pa[i]),
            "p_cand": float(pb[i]),
            "abs_prob_diff": float(pdiff[i]),
            "pred_ref": int(preds_a[i]),
            "pred_cand": int(preds_b[i]),
        }
        for i in range(len(sample_ids))
        if bool(preds_a[i] != preds_b[i])
    ]

    max_prob_diff = float(np.max(pdiff))
    return {
        "ref_compute_mode": ref_mode,
        "cand_compute_mode": cand_mode,
        "num_samples": len(sample_ids),
        "max_abs_logit_diff": float(np.max(ldiff)),
        "mean_abs_logit_diff": float(np.mean(ldiff)),
        "max_abs_prob_diff": max_prob_diff,
        "mean_abs_prob_diff": float(np.mean(pdiff)),
        "tolerance_max_abs_prob_diff": float(tolerance),
        "tolerance_passed": bool(max_prob_diff <= tolerance),
        "samples_exceeding_tolerance_count": len(exceed_samples),
        "samples_exceeding_tolerance": exceed_samples,
        "decision_agreement_at_threshold": agreement,
        "label_flip_count": len(flip_samples),
        "label_flip_samples": flip_samples,
        "ref_metrics": compute_binary_metrics(y_true, pa, threshold=threshold),
        "cand_metrics": compute_binary_metrics(y_true, pb, threshold=threshold),
    }


@torch.inference_mode()
def export_mobilenet_selective_fp32(
    checkpoint_path: str | Path = DEFAULT_MOBILENET_CHECKPOINT,
    export_weights_path: str | Path = DEFAULT_MOBILENET_SELECTIVE_WEIGHTS,
    metadata_json_path: str | Path = DEFAULT_MOBILENET_SELECTIVE_META,
    val_manifest: str | Path = PROJECT_ROOT / "data" / "processed" / "dagm_1_6" / "val.csv",
    previous_fp16_metadata_path: str | Path | None = DEFAULT_MOBILENET_FP16_META,
    project_root: str | Path = PROJECT_ROOT,
    smoke_test_samples: int = 16,
    max_prob_diff_tolerance: float = 0.02,
    batch_size: int = 32,
) -> dict[str, object]:
    """Export selective-FP32 MobileNetV3 weights and run 16-sample + full-val audit."""
    ckpt_path = Path(checkpoint_path).resolve()
    weights_out = Path(export_weights_path).resolve()
    meta_out = Path(metadata_json_path).resolve()
    val_path = Path(val_manifest).resolve()
    proj_root = Path(project_root).resolve()

    if val_path.name.lower() == "test.csv":
        raise ValueError(f"Selective export audit must never load test.csv ({val_path}).")

    # Protect ResNet50 dirs, original FP32 checkpoint, and previous all-FP16 export.
    for protected_dir in (
        (proj_root / "checkpoints" / "dagm_1_6").resolve(),
        (proj_root / "checkpoints" / "week3_recall").resolve(),
    ):
        if ckpt_path.is_relative_to(protected_dir):
            raise ValueError(
                f"Refusing to export protected ResNet50 checkpoint: {ckpt_path}"
            )
    if ckpt_path.parent == (proj_root / "checkpoints").resolve():
        raise ValueError(
            f"Refusing to export Week 1 root ResNet50 checkpoint: {ckpt_path}"
        )
    for reserved_target in (
        ckpt_path,
        (proj_root / "checkpoints" / "mobilenetv3_small" / "mobilenetv3_small_fp16_weights.pt").resolve(),
        (proj_root / "checkpoints" / "mobilenetv3_small" / "mobilenetv3_small_fp16_metadata.json").resolve(),
    ):
        if weights_out == reserved_target or meta_out == reserved_target:
            raise ValueError(
                f"Refusing to overwrite existing reference/all-FP16 artifact: {reserved_target}"
            )

    assert_safe_mobilenet_output_dir(weights_out.parent, project_root=proj_root)
    assert_safe_mobilenet_output_dir(meta_out.parent, project_root=proj_root)

    fp32_model, ckpt_meta, src_sha256 = load_mobilenet_checkpoint(
        ckpt_path, map_location="cpu", weights_only=False
    )
    if not ckpt_meta:
        raise ValueError(
            f"Source checkpoint {ckpt_path} must be a full MobileNetV3 checkpoint with metadata."
        )
    src_size_bytes = ckpt_path.stat().st_size
    ckpt_cfg = ckpt_meta.get("config", {})
    image_size = int(ckpt_cfg.get("image_size", 224)) if isinstance(ckpt_cfg, dict) else 224
    dropout = float(ckpt_cfg.get("dropout", 0.2)) if isinstance(ckpt_cfg, dict) else 0.2
    selected_threshold = float(ckpt_meta.get("best_threshold", 0.50))

    roles = classify_mobilenet_state_dict_roles(fp32_model)
    selective_state_dict: dict[str, torch.Tensor] = {}
    for key, tensor in fp32_model.state_dict().items():
        if not tensor.is_floating_point() or roles[key] in SELECTIVE_FP32_ROLES:
            selective_state_dict[key] = tensor.detach().cpu().float() if tensor.is_floating_point() else tensor.detach().cpu().clone()
        else:
            selective_state_dict[key] = tensor.detach().cpu().half()

    weights_out.parent.mkdir(parents=True, exist_ok=True)
    meta_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(selective_state_dict, weights_out)

    artifact_size_bytes = weights_out.stat().st_size
    artifact_size_mb_decimal = round(artifact_size_bytes / 1_000_000.0, 4)
    artifact_size_mib = round(artifact_size_bytes / float(1024 ** 2), 4)
    below_10mb_decimal = artifact_size_bytes < TEN_MB_DECIMAL_BYTES
    below_10mb_binary = artifact_size_bytes < TEN_MIB_BINARY_BYTES

    # Strict mixed-dtype reload verification
    selective_model, role_inventory, selective_sha256 = load_mobilenet_selective_checkpoint(
        weights_out, dropout=dropout, map_location="cpu"
    )

    val_ds = DAGMDefectDataset(
        manifest_path=val_path,
        project_root=proj_root,
        transform=build_transforms(image_size=image_size, is_train=False),
    )
    sources = {str(r["source_split"]) for r in val_ds.records}
    if "Test" in sources:
        raise ValueError(f"Validation audit manifest contains Test records: {sources}")
    if len(val_ds) == 0:
        raise ValueError(f"Validation manifest {val_path} has zero samples.")

    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    sample_ids = [str(r["sample_id"]) for r in val_ds.records]
    smoke_count = min(smoke_test_samples, len(val_ds))
    smoke_indices = np.linspace(0, len(val_ds) - 1, num=smoke_count, dtype=int).tolist()
    smoke_ids = [sample_ids[i] for i in smoke_indices]

    # CPU evaluation (FP32 reference vs. FP32 CPU fallback from selective weights)
    fp32_cpu = fp32_model.cpu().eval()
    sel_cpu_fallback = prepare_selective_cpu_fallback_model(selective_model)
    cpu_ref_logits_list, cpu_cand_logits_list, y_list = [], [], []
    for imgs, lbls in val_loader:
        y_list.append(lbls.numpy())
        cpu_ref_logits_list.append(fp32_cpu(imgs).squeeze(1).cpu())
        cpu_cand_logits_list.append(sel_cpu_fallback(imgs).squeeze(1).cpu())
    y_true = np.concatenate(y_list)
    logits_cpu_ref = torch.cat(cpu_ref_logits_list).unsqueeze(1)
    logits_cpu_cand = torch.cat(cpu_cand_logits_list).unsqueeze(1)
    verify_selective_module_dtypes(selective_model)

    cpu_full_audit = _compute_parity_summary(
        logits_ref=logits_cpu_ref,
        logits_cand=logits_cpu_cand,
        y_true=y_true,
        sample_ids=sample_ids,
        threshold=selected_threshold,
        tolerance=max_prob_diff_tolerance,
        ref_mode="cpu_fp32",
        cand_mode="cpu_fp32_from_selective_weights",
    )
    cpu_smoke = _compute_parity_summary(
        logits_ref=logits_cpu_ref[smoke_indices],
        logits_cand=logits_cpu_cand[smoke_indices],
        y_true=y_true[smoke_indices],
        sample_ids=smoke_ids,
        threshold=selected_threshold,
        tolerance=max_prob_diff_tolerance,
        ref_mode="cpu_fp32",
        cand_mode="cpu_fp32_from_selective_weights",
    )

    cuda_full_audit: dict[str, object] | None = None
    cuda_smoke: dict[str, object] | None = None
    if torch.cuda.is_available():
        fp32_cuda = fp32_model.to("cuda").eval()
        sel_cuda = selective_model.to("cuda").eval()
        verify_selective_module_dtypes(sel_cuda)
        cuda_ref_list, cuda_cand_list = [], []
        for imgs, _ in val_loader:
            xc = imgs.to("cuda", dtype=torch.float32)
            with torch.amp.autocast("cuda", enabled=True):
                cuda_ref_list.append(fp32_cuda(xc).float().cpu().squeeze(1))
                cuda_cand_list.append(sel_cuda(xc).float().cpu().squeeze(1))
        verify_selective_module_dtypes(sel_cuda)
        logits_cuda_ref = torch.cat(cuda_ref_list).unsqueeze(1)
        logits_cuda_cand = torch.cat(cuda_cand_list).unsqueeze(1)

        cuda_full_audit = _compute_parity_summary(
            logits_ref=logits_cuda_ref,
            logits_cand=logits_cuda_cand,
            y_true=y_true,
            sample_ids=sample_ids,
            threshold=selected_threshold,
            tolerance=max_prob_diff_tolerance,
            ref_mode="cuda_amp",
            cand_mode="cuda_amp_selective_fp32",
        )
        cuda_smoke = _compute_parity_summary(
            logits_ref=logits_cuda_ref[smoke_indices],
            logits_cand=logits_cuda_cand[smoke_indices],
            y_true=y_true[smoke_indices],
            sample_ids=smoke_ids,
            threshold=selected_threshold,
            tolerance=max_prob_diff_tolerance,
            ref_mode="cuda_amp",
            cand_mode="cuda_amp_selective_fp32",
        )
        # Return selective_model cleanly to CPU and re-verify preserved dtypes.
        selective_model.to("cpu")
        verify_selective_module_dtypes(selective_model)

    prev_fp16_summary: dict[str, object] | None = None
    if previous_fp16_metadata_path is not None and Path(previous_fp16_metadata_path).is_file():
        prev_raw = json.loads(Path(previous_fp16_metadata_path).read_text(encoding="utf-8"))
        prev_fp16_summary = {
            "weights_path": prev_raw.get("artifact", {}).get("weights_path"),
            "weights_sha256": prev_raw.get("artifact", {}).get("weights_sha256"),
            "size_bytes": prev_raw.get("artifact", {}).get("size_bytes"),
            "dtype_policy": "all_floating_tensors_float16",
            "smoke_test_parity_recorded": prev_raw.get("parity_verification"),
        }

    smoke_passed = bool(
        cpu_smoke["tolerance_passed"]
        and (cuda_smoke is None or cuda_smoke["tolerance_passed"])
    )
    full_val_passed = bool(
        cpu_full_audit["tolerance_passed"]
        and (cuda_full_audit is None or cuda_full_audit["tolerance_passed"])
    )
    target_recall_met_val = bool(
        ckpt_meta.get("target_recall_met", False)
    )

    metadata: dict[str, object] = {
        "architecture": MOBILENET_ARCH,
        "task": "binary_defect_classification",
        "export_format": "pytorch_weights_only_selective_fp32_fp16_state_dict",
        "input_shape": [1, 3, image_size, image_size],
        "normalization": {
            "mean": list(IMAGENET_MEAN),
            "std": list(IMAGENET_STD),
        },
        "selected_threshold": selected_threshold,
        "original_fp32_checkpoint": {
            "path": str(ckpt_path),
            "sha256": src_sha256,
            "size_bytes": src_size_bytes,
            "best_epoch": ckpt_meta.get("epoch"),
            "best_val_loss": ckpt_meta.get("best_val_loss"),
            "accuracy_constraint_satisfied_on_val": ckpt_meta.get(
                "accuracy_constraint_satisfied"
            ),
            "target_recall_met_on_val": target_recall_met_val,
            "target_recall": 0.91,
            "val_metrics_selected_recorded": ckpt_meta.get("val_metrics_selected"),
        },
        "previous_all_fp16_export": prev_fp16_summary,
        "selective_fp32_export": {
            "weights_path": str(weights_out),
            "weights_sha256": selective_sha256,
            "size_bytes": artifact_size_bytes,
            "size_mb_decimal": artifact_size_mb_decimal,
            "size_mib_binary": artifact_size_mib,
            "below_10mb_decimal": below_10mb_decimal,
            "below_10mib_binary": below_10mb_binary,
            "below_10mb_portal_limit": below_10mb_decimal and below_10mb_binary,
            "strict_mixed_dtype_load_verified": True,
            "per_module_dtype_policy": {
                "preserved_fp32_roles": list(SELECTIVE_FP32_ROLES),
                "fp16_roles": list(SELECTIVE_FP16_ROLES),
            },
            "role_inventory": role_inventory,
        },
        "parity_smoke_test_subset": {
            "scope": "subset_smoke_test",
            "manifest": str(val_path),
            "num_samples": smoke_count,
            "total_val_samples": len(val_ds),
            "coverage_fraction": round(smoke_count / len(val_ds), 4),
            "sample_ids": smoke_ids,
            "passed": smoke_passed,
            "cuda": cuda_smoke,
            "cpu_fallback": cpu_smoke,
        },
        "full_validation_parity_audit": {
            "scope": "full_validation_split",
            "manifest": str(val_path),
            "num_samples": len(val_ds),
            "coverage_fraction": 1.0,
            "threshold_used": selected_threshold,
            "tolerance_max_abs_prob_diff": max_prob_diff_tolerance,
            "passed": full_val_passed,
            "cuda": cuda_full_audit,
            "cpu_fallback": cpu_full_audit,
        },
        "target_recall_status_note": (
            f"Validation recall is {ckpt_meta.get('val_metrics_selected', {}).get('recall', 'N/A')} "
            "(below the 0.91 target recall); target_recall_met_on_val is False."
        ),
        "production_readiness_disclaimer": (
            "Passing weights-only file-size (<10 MB) and FP32/selective-FP32 validation "
            "parity checks verifies technical export fidelity on DAGM 2007 proxy validation "
            "data only. It does NOT establish 91% recall attainment, real-garment accuracy, "
            "or production readiness for Weave Perfect Apparel."
        ),
    }
    meta_out.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def _to_portable_path(path: str | Path, project_root: Path) -> str:
    """Return a POSIX path relative to ``project_root`` without host-specific prefixes."""
    resolved_root = project_root.resolve()
    raw_str = str(path).replace("\\", "/")
    candidate = Path(path).resolve()
    if candidate.is_relative_to(resolved_root):
        return candidate.relative_to(resolved_root).as_posix()
    marker = f"/{PROJECT_ROOT.name}/"
    if marker in raw_str:
        return raw_str.split(marker, 1)[1].lstrip("/")
    return Path(raw_str).name if raw_str.startswith(("/mnt/", "/home/", "/Users/")) else raw_str


def _validate_mobilenet_fp32_export_paths(
    ckpt_path: Path,
    weights_out: Path,
    meta_out: Path,
    val_path: Path,
    proj_root: Path,
) -> None:
    if val_path.name.lower() == "test.csv":
        raise ValueError(f"Full FP32 export audit must never load test.csv ({val_path}).")

    if weights_out == meta_out:
        raise ValueError(
            f"weights_out and meta_out must be distinct paths; both resolved to {weights_out}"
        )

    for protected_dir in (
        (proj_root / "checkpoints" / "dagm_1_6").resolve(),
        (proj_root / "checkpoints" / "week3_recall").resolve(),
    ):
        if ckpt_path.is_relative_to(protected_dir):
            raise ValueError(
                f"Refusing to export protected ResNet50 checkpoint: {ckpt_path}"
            )
    if ckpt_path.parent == (proj_root / "checkpoints").resolve():
        raise ValueError(
            f"Refusing to export Week 1 root ResNet50 checkpoint: {ckpt_path}"
        )

    reserved_artifacts = (
        ckpt_path,
        (proj_root / "checkpoints" / "mobilenetv3_small" / "best_mobilenetv3_small.pt").resolve(),
        (proj_root / "checkpoints" / "mobilenetv3_small" / "mobilenetv3_small_fp16_weights.pt").resolve(),
        (proj_root / "checkpoints" / "mobilenetv3_small" / "mobilenetv3_small_fp16_metadata.json").resolve(),
        (proj_root / "checkpoints" / "mobilenetv3_small" / "mobilenetv3_small_selective_fp32_weights.pt").resolve(),
        (proj_root / "checkpoints" / "mobilenetv3_small" / "mobilenetv3_small_selective_fp32_metadata.json").resolve(),
        (proj_root / "checkpoints" / "mobilenetv3_small" / "training_history.json").resolve(),
        (proj_root / "checkpoints" / "mobilenetv3_small" / "experiment_config.json").resolve(),
    )
    for reserved_target in reserved_artifacts:
        if weights_out == reserved_target or meta_out == reserved_target:
            raise ValueError(
                f"Refusing to overwrite protected/existing artifact: {reserved_target}"
            )

    assert_safe_mobilenet_output_dir(weights_out.parent, project_root=proj_root)
    assert_safe_mobilenet_output_dir(meta_out.parent, project_root=proj_root)


def load_mobilenet_fp32_weights_only(
    weights_path: str | Path,
    dropout: float = 0.2,
    map_location: str | torch.device = "cpu",
) -> tuple[nn.Module, dict[str, dict[str, int | str]], str]:
    """Strictly load a Full FP32 MobileNetV3-Small weights-only state dictionary."""
    ckpt_path = Path(weights_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Full FP32 MobileNetV3 weights file not found: {ckpt_path}")

    weights_sha256 = compute_file_sha256(ckpt_path)
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid weights format in {ckpt_path}: expected dict.")
    for forbidden_key in ("model_state_dict", "optimizer_state_dict", "scheduler_state_dict"):
        if forbidden_key in raw:
            raise ValueError(
                f"Expected weights-only state_dict in {ckpt_path}; found {forbidden_key!r}."
            )
    if "fc.1.weight" in raw:
        raise ValueError(f"Refusing to load non-MobileNet (ResNet) weights: {ckpt_path}")

    for required_key in ("classifier.3.weight", "classifier.3.bias"):
        if required_key not in raw:
            raise ValueError(
                f"Full FP32 MobileNetV3 weights {ckpt_path} missing {required_key!r}."
            )
    if tuple(raw["classifier.3.weight"].shape) != (1, 1024) or tuple(
        raw["classifier.3.bias"].shape
    ) != (1,):
        raise ValueError(
            f"Incompatible binary head shapes in {ckpt_path}: "
            f"{tuple(raw['classifier.3.weight'].shape)} / {tuple(raw['classifier.3.bias'].shape)}"
        )

    model = build_mobilenetv3_small_classifier(pretrained=False, dropout=dropout)
    expected_sd = model.state_dict()
    missing_keys = set(expected_sd) - set(raw)
    extra_keys = set(raw) - set(expected_sd)
    if missing_keys or extra_keys:
        raise ValueError(
            f"State_dict key mismatch in {ckpt_path}: "
            f"missing={sorted(missing_keys)[:5]}, unexpected={sorted(extra_keys)[:5]}"
        )

    dtype_inventory: dict[str, dict[str, int | str]] = {}
    for key, exp_tensor in expected_sd.items():
        got_tensor = raw[key]
        if tuple(got_tensor.shape) != tuple(exp_tensor.shape):
            raise ValueError(
                f"Shape mismatch on {key!r}: expected {tuple(exp_tensor.shape)}, "
                f"got {tuple(got_tensor.shape)}"
            )
        if exp_tensor.is_floating_point() and got_tensor.dtype != torch.float32:
            raise ValueError(
                f"Floating tensor {key!r} must remain torch.float32, got {got_tensor.dtype}"
            )
        if got_tensor.dtype != exp_tensor.dtype:
            raise ValueError(
                f"Buffer dtype mismatch on {key!r}: expected {exp_tensor.dtype}, got {got_tensor.dtype}"
            )
        dtype_name = str(got_tensor.dtype).replace("torch.", "")
        bucket = dtype_inventory.setdefault(
            dtype_name,
            {"tensors": 0, "elements": 0, "tensor_bytes": 0, "dtype": dtype_name},
        )
        bucket["tensors"] = int(bucket["tensors"]) + 1
        bucket["elements"] = int(bucket["elements"]) + int(got_tensor.numel())
        bucket["tensor_bytes"] = int(bucket["tensor_bytes"]) + int(
            got_tensor.numel() * got_tensor.element_size()
        )

    model.load_state_dict(raw, strict=True)
    for key, raw_tensor in raw.items():
        if not torch.equal(model.state_dict()[key].cpu(), raw_tensor.cpu()):
            raise RuntimeError(f"Tensor restoration mismatch on {key!r}")

    target_device = torch.device(map_location)
    if target_device.type != "cpu":
        model = model.to(target_device)
    return model, dtype_inventory, weights_sha256


@torch.inference_mode()
def _collect_loader_logits(
    ref_model: nn.Module,
    cand_model: nn.Module,
    val_loader: DataLoader,
    device: str,
    use_amp: bool,
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    ref_eval = ref_model.to(device).eval()
    cand_eval = cand_model.to(device).eval()
    ref_logits_list, cand_logits_list, y_list = [], [], []
    for imgs, lbls in val_loader:
        y_list.append(lbls.numpy())
        x = imgs.to(device, dtype=torch.float32)
        if device == "cuda":
            with torch.amp.autocast("cuda", enabled=use_amp):
                ref_logits_list.append(ref_eval(x).float().cpu().squeeze(1))
                cand_logits_list.append(cand_eval(x).float().cpu().squeeze(1))
        else:
            ref_logits_list.append(ref_eval(x).float().cpu().squeeze(1))
            cand_logits_list.append(cand_eval(x).float().cpu().squeeze(1))
    ref_eval.to("cpu")
    cand_eval.to("cpu")
    return (
        torch.cat(ref_logits_list).unsqueeze(1),
        torch.cat(cand_logits_list).unsqueeze(1),
        np.concatenate(y_list),
    )


@torch.inference_mode()
def export_mobilenet_fp32(
    checkpoint_path: str | Path = DEFAULT_MOBILENET_CHECKPOINT,
    export_weights_path: str | Path = DEFAULT_MOBILENET_FP32_WEIGHTS,
    metadata_json_path: str | Path = DEFAULT_MOBILENET_FP32_META,
    val_manifest: str | Path = PROJECT_ROOT / "data" / "processed" / "dagm_1_6" / "val.csv",
    project_root: str | Path = PROJECT_ROOT,
    batch_size: int = 32,
) -> dict[str, object]:
    """Export MobileNetV3-Small checkpoint as weights-only Full FP32 state_dict + audit."""
    ckpt_path = Path(checkpoint_path).resolve()
    weights_out = Path(export_weights_path).resolve()
    meta_out = Path(metadata_json_path).resolve()
    val_path = Path(val_manifest).resolve()
    proj_root = Path(project_root).resolve()

    _validate_mobilenet_fp32_export_paths(
        ckpt_path=ckpt_path,
        weights_out=weights_out,
        meta_out=meta_out,
        val_path=val_path,
        proj_root=proj_root,
    )

    fp32_model, ckpt_meta, src_sha256 = load_mobilenet_checkpoint(
        ckpt_path, map_location="cpu", weights_only=False
    )
    if not ckpt_meta:
        raise ValueError(
            f"Source checkpoint {ckpt_path} must be a full MobileNetV3 checkpoint with metadata."
        )
    src_size_bytes = ckpt_path.stat().st_size
    ckpt_cfg = ckpt_meta.get("config", {})
    image_size = int(ckpt_cfg.get("image_size", 224)) if isinstance(ckpt_cfg, dict) else 224
    dropout = float(ckpt_cfg.get("dropout", 0.2)) if isinstance(ckpt_cfg, dict) else 0.2
    selected_threshold = float(ckpt_meta.get("best_threshold", 0.28))

    fp32_state_dict: dict[str, torch.Tensor] = {}
    for key, tensor in fp32_model.state_dict().items():
        if tensor.is_floating_point():
            fp32_state_dict[key] = tensor.detach().cpu().float().contiguous()
        else:
            fp32_state_dict[key] = tensor.detach().cpu().clone()

    weights_out.parent.mkdir(parents=True, exist_ok=True)
    meta_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(fp32_state_dict, weights_out)

    artifact_size_bytes = weights_out.stat().st_size
    artifact_size_mb_decimal = round(artifact_size_bytes / 1_000_000.0, 4)
    artifact_size_mib = round(artifact_size_bytes / float(1024 ** 2), 4)
    below_10mb_decimal = artifact_size_bytes < TEN_MB_DECIMAL_BYTES
    below_10mb_binary = artifact_size_bytes < TEN_MIB_BINARY_BYTES

    reloaded_model, tensor_inventory, weights_sha256 = load_mobilenet_fp32_weights_only(
        weights_out, dropout=dropout, map_location="cpu"
    )
    ref_sd = fp32_model.state_dict()
    reloaded_sd = reloaded_model.state_dict()
    max_sd_diff = max(
        float((ref_sd[k].float() - reloaded_sd[k].float()).abs().max())
        for k in ref_sd
    )
    exact_sd_equal = all(torch.equal(ref_sd[k].cpu(), reloaded_sd[k].cpu()) for k in ref_sd)
    if not exact_sd_equal or max_sd_diff != 0.0:
        raise RuntimeError(
            f"Reloaded FP32 state_dict differs from source checkpoint: max_diff={max_sd_diff}"
        )

    val_ds = DAGMDefectDataset(
        manifest_path=val_path,
        project_root=proj_root,
        transform=build_transforms(image_size=image_size, is_train=False),
    )
    sources = {str(r["source_split"]) for r in val_ds.records}
    if "Test" in sources:
        raise ValueError(f"Parity validation manifest contains Test records: {sources}")
    if len(val_ds) == 0:
        raise ValueError(f"Validation manifest {val_path} has zero samples.")

    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    sample_ids = [str(r["sample_id"]) for r in val_ds.records]

    logits_cpu_ref, logits_cpu_cand, y_true = _collect_loader_logits(
        fp32_model, reloaded_model, val_loader, device="cpu", use_amp=False
    )
    cpu_parity = _compute_parity_summary(
        logits_ref=logits_cpu_ref,
        logits_cand=logits_cpu_cand,
        y_true=y_true,
        sample_ids=sample_ids,
        threshold=selected_threshold,
        tolerance=0.0,
        ref_mode="cpu_fp32",
        cand_mode="cpu_fp32_from_fp32_weights",
    )

    cuda_amp_parity: dict[str, object] | None = None
    cuda_fp32_parity: dict[str, object] | None = None
    if torch.cuda.is_available():
        logits_cuda_amp_ref, logits_cuda_amp_cand, _ = _collect_loader_logits(
            fp32_model, reloaded_model, val_loader, device="cuda", use_amp=True
        )
        cuda_amp_parity = _compute_parity_summary(
            logits_ref=logits_cuda_amp_ref,
            logits_cand=logits_cuda_amp_cand,
            y_true=y_true,
            sample_ids=sample_ids,
            threshold=selected_threshold,
            tolerance=0.0,
            ref_mode="cuda_amp",
            cand_mode="cuda_amp_from_fp32_weights",
        )

        logits_cuda_fp32_ref, logits_cuda_fp32_cand, _ = _collect_loader_logits(
            fp32_model, reloaded_model, val_loader, device="cuda", use_amp=False
        )
        cuda_fp32_parity = _compute_parity_summary(
            logits_ref=logits_cuda_fp32_ref,
            logits_cand=logits_cuda_fp32_cand,
            y_true=y_true,
            sample_ids=sample_ids,
            threshold=selected_threshold,
            tolerance=0.0,
            ref_mode="cuda_fp32_no_amp",
            cand_mode="cuda_fp32_no_amp_from_fp32_weights",
        )

    for mode_name, summary in (
        ("cpu_fp32", cpu_parity),
        ("cuda_amp", cuda_amp_parity),
        ("cuda_fp32_no_amp", cuda_fp32_parity),
    ):
        if summary is None:
            continue
        if (
            summary["max_abs_logit_diff"] != 0.0
            or summary["max_abs_prob_diff"] != 0.0
            or summary["label_flip_count"] != 0
        ):
            raise RuntimeError(f"Non-zero FP32 parity difference detected in {mode_name}: {summary}")

    preproc_meta = ckpt_meta.get(
        "preprocessing",
        {
            "input_size": [image_size, image_size],
            "color_mode": "RGB",
            "interpolation": "BILINEAR",
            "normalization": {"mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)},
        },
    )
    target_recall_met_val = bool(ckpt_meta.get("target_recall_met", False))

    rel_source_checkpoint = _to_portable_path(ckpt_path, proj_root)
    rel_weights_path = _to_portable_path(weights_out, proj_root)
    rel_metadata_path = _to_portable_path(meta_out, proj_root)
    rel_val_manifest = _to_portable_path(val_path, proj_root)
    raw_train_manifest = ckpt_cfg.get("train_manifest") if isinstance(ckpt_cfg, dict) else None
    rel_train_manifest = (
        _to_portable_path(raw_train_manifest, proj_root)
        if raw_train_manifest is not None
        else None
    )

    loading_example_code = "\n".join(
        [
            "import torch",
            "from PIL import Image",
            "from src.data.dataset import build_transforms",
            "from src.models.mobilenetv3 import load_mobilenet_fp32_weights_only",
            "",
            f'model, _, _ = load_mobilenet_fp32_weights_only("{rel_weights_path}", dropout={dropout})',
            'device = "cuda" if torch.cuda.is_available() else "cpu"',
            "model = model.to(device).eval()",
            f"transform = build_transforms(image_size={image_size}, is_train=False)",
            'image = transform(Image.open("sample.png").convert("RGB")).unsqueeze(0).to(device)',
            "with torch.inference_mode():",
            '    # Use torch.amp.autocast("cuda", enabled=True) to match the 0.28 CUDA AMP validation point (84.27% recall);',
            "    # pure FP32 inference (CPU or non-AMP CUDA) yields 80.90% validation recall at threshold 0.28.",
            '    with torch.amp.autocast("cuda", enabled=(device == "cuda")):',
            "        prob = torch.sigmoid(model(image)).item()",
            f"is_defective = prob >= {selected_threshold}",
        ]
    )

    cuda_amp_recall = (
        cuda_amp_parity["cand_metrics"]["recall"]
        if cuda_amp_parity is not None
        else ckpt_meta.get("val_metrics_selected", {}).get("recall")
    )
    pure_fp32_recall = cpu_parity["cand_metrics"]["recall"]

    metadata: dict[str, object] = {
        "architecture": MOBILENET_ARCH,
        "task": "binary_defect_classification",
        "export_format": "pytorch_weights_only_fp32_state_dict",
        "dtype_policy": "all_floating_tensors_float32_buffers_preserved",
        "num_outputs": 1,
        "output_activation": "sigmoid",
        "dropout": dropout,
        "selected_threshold": selected_threshold,
        "preprocessing": {
            "input_shape": [1, 3, image_size, image_size],
            "input_size": preproc_meta.get("input_size", [image_size, image_size]),
            "color_mode": preproc_meta.get("color_mode", "RGB"),
            "interpolation": preproc_meta.get("interpolation", "BILINEAR"),
            "normalization": preproc_meta.get(
                "normalization",
                {"mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)},
            ),
        },
        "checkpoint_provenance": {
            "source_checkpoint": rel_source_checkpoint,
            "source_checkpoint_sha256": src_sha256,
            "source_checkpoint_size_bytes": src_size_bytes,
            "best_epoch": ckpt_meta.get("epoch"),
            "best_val_loss": ckpt_meta.get("best_val_loss"),
            "pos_weight": ckpt_meta.get("pos_weight"),
            "accuracy_constraint_satisfied_on_val": ckpt_meta.get(
                "accuracy_constraint_satisfied"
            ),
            "target_recall": 0.91,
            "target_recall_met_on_val": target_recall_met_val,
            "train_manifest": rel_train_manifest,
            "val_manifest": rel_val_manifest,
            "test_evaluation_performed": False,
        },
        "artifact": {
            "weights_path": rel_weights_path,
            "metadata_path": rel_metadata_path,
            "weights_sha256": weights_sha256,
            "size_bytes": artifact_size_bytes,
            "size_mb_decimal": artifact_size_mb_decimal,
            "size_mib_binary": artifact_size_mib,
            "below_10mb_decimal": below_10mb_decimal,
            "below_10mib_binary": below_10mb_binary,
            "below_10mb_portal_limit": below_10mb_decimal and below_10mb_binary,
            "weights_only_state_dict_only": True,
            "strict_load_verified": True,
            "exact_state_dict_equal": exact_sd_equal,
            "max_state_dict_abs_diff": max_sd_diff,
            "tensor_inventory": tensor_inventory,
        },
        "validation_split_provenance": {
            "manifest": rel_val_manifest,
            "num_samples": len(val_ds),
            "support_neg": int((y_true == 0).sum()),
            "support_pos": int((y_true == 1).sum()),
            "source_splits": sorted(sources),
            "only_val_csv_used_for_parity": True,
            "test_csv_accessed": False,
        },
        "parity_verification": {
            "tolerance_max_abs_prob_diff": 0.0,
            "exact_zero_diff_verified": True,
            "cuda_amp": cuda_amp_parity,
            "cuda_fp32_no_amp": cuda_fp32_parity,
            "cpu_fp32": cpu_parity,
        },
        "validation_performance": {
            "selected_threshold": selected_threshold,
            "threshold_selection_runtime_mode": "cuda_amp",
            "runtime_mode_note": (
                f"Threshold {selected_threshold:.2f} and validation recall "
                f"{cuda_amp_recall:.4%} correspond to CUDA AMP execution. "
                f"Pure FP32 inference without AMP (CPU FP32 or pure CUDA FP32) produces "
                f"different borderline probabilities near {selected_threshold:.2f} and "
                f"validation recall {pure_fp32_recall:.4%}."
                if cuda_amp_recall is not None
                else "Validated in pure CPU FP32 mode (CUDA unavailable in this environment)."
            ),
            "cuda_amp_metrics": (
                cuda_amp_parity["cand_metrics"] if cuda_amp_parity is not None else None
            ),
            "pure_fp32_cuda_metrics": (
                cuda_fp32_parity["cand_metrics"] if cuda_fp32_parity is not None else None
            ),
            "pure_fp32_cpu_metrics": cpu_parity["cand_metrics"],
            "recorded_checkpoint_val_metrics": ckpt_meta.get("val_metrics_selected"),
        },
        "target_recall_status_note": (
            f"Validation recall is {cuda_amp_recall:.4%} under CUDA AMP and "
            f"{pure_fp32_recall:.4%} under pure FP32 (target_recall=91.00%, "
            "target_recall_met_on_val=False). No MobileNetV3 test-set evaluation has been performed."
            if cuda_amp_recall is not None
            else "target_recall_met_on_val=False; no MobileNetV3 test-set evaluation has been performed."
        ),
        "loading_and_inference_example": {
            "recommended_execution_mode_for_recorded_val_recall": "cuda_amp",
            "pure_fp32_fallback_mode_note": (
                "Pure FP32 (cpu_fp32 or cuda_fp32_no_amp) is fully supported with zero "
                "quantization loss, but alters borderline predictions near threshold 0.28 "
                "(80.90% vs 84.27% validation recall)."
            ),
            "python_snippet": loading_example_code,
        },
        "production_readiness_disclaimer": (
            "Passing weights-only Full FP32 file-size (<10 MB) and exact parity checks "
            "verifies weight serialization integrity on DAGM 2007 proxy validation data "
            "only. The 91% recall target was not met on validation, no MobileNetV3 test-set "
            "evaluation has been performed, and this export does NOT establish real-garment "
            "accuracy or production readiness for Weave Perfect Apparel."
        ),
    }
    meta_out.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


__all__ = [
    "DEFAULT_MOBILENET_CHECKPOINT",
    "DEFAULT_MOBILENET_FP16_META",
    "DEFAULT_MOBILENET_FP16_WEIGHTS",
    "DEFAULT_MOBILENET_FP32_META",
    "DEFAULT_MOBILENET_FP32_WEIGHTS",
    "DEFAULT_MOBILENET_OUTPUT_DIR",
    "DEFAULT_MOBILENET_SELECTIVE_META",
    "DEFAULT_MOBILENET_SELECTIVE_WEIGHTS",
    "MOBILENET_ARCH",
    "SELECTIVE_FP16_ROLES",
    "SELECTIVE_FP32_ROLES",
    "apply_selective_module_dtypes",
    "assert_safe_mobilenet_output_dir",
    "build_mobilenetv3_small_classifier",
    "classify_mobilenet_state_dict_roles",
    "export_mobilenet_fp16",
    "export_mobilenet_fp32",
    "export_mobilenet_selective_fp32",
    "freeze_mobilenet_backbone",
    "get_mobilenet_parameter_groups",
    "load_mobilenet_checkpoint",
    "load_mobilenet_fp32_weights_only",
    "load_mobilenet_selective_checkpoint",
    "prepare_selective_cpu_fallback_model",
    "run_selective_inference",
    "set_stage_eval_modes",
    "unfreeze_mobilenet_tail",
    "verify_selective_module_dtypes",
]
