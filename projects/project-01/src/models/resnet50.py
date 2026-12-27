"""ResNet50 transfer learning classifier for binary garment defect detection."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn
from torchvision.models import ResNet50_Weights, resnet50

from src.data.prepare_dataset import PROJECT_ROOT

DEFAULT_TORCH_HOME = PROJECT_ROOT / ".cache" / "torch"


def configure_torch_home(torch_home: str | Path = DEFAULT_TORCH_HOME) -> Path:
    """Direct PyTorch Hub downloads/caches strictly inside ``project-01``."""
    resolved = Path(torch_home).resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    os.environ["TORCH_HOME"] = str(resolved)
    torch.hub.set_dir(str(resolved / "hub"))
    return resolved


def build_resnet50_classifier(
    pretrained: bool = True,
    dropout: float = 0.3,
    weights_path: str | Path | None = None,
    torch_home: str | Path = DEFAULT_TORCH_HOME,
) -> nn.Module:
    """Build a ResNet50 binary classifier outputting a single logit per sample.

    When ``pretrained=True`` and ``weights_path`` is omitted, ImageNet
    ``ResNet50_Weights.IMAGENET1K_V2`` weights are loaded (cached under
    ``torch_home``). Setting ``pretrained=False`` avoids any weight download.
    """
    if weights_path is not None:
        model = resnet50(weights=None)
        state_dict = torch.load(Path(weights_path), map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict)
    elif pretrained:
        configure_torch_home(torch_home)
        model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    else:
        model = resnet50(weights=None)

    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, 1),
    )
    return model


def compute_file_sha256(file_path: str | Path) -> str:
    """Compute uppercase SHA-256 hex digest of a file."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"File not found for SHA-256 calculation: {path}")
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def load_checkpoint_into_classifier(
    checkpoint_path: str | Path,
    dropout: float = 0.3,
    map_location: str | torch.device = "cpu",
) -> tuple[nn.Module, dict[str, object], str]:
    """Load a full binary ResNet50 training checkpoint with strict head verification.

    Builds the binary classifier with ``pretrained=False``, loads ``model_state_dict``
    with ``strict=True``, verifies the binary classification head weights match
    the checkpoint tensors, and returns ``(model, checkpoint_dict, sha256)``.
    """
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")

    ckpt_sha256 = compute_file_sha256(ckpt_path)
    ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        raise ValueError(
            f"Invalid checkpoint format in {ckpt_path}: missing 'model_state_dict' key."
        )

    state_dict = ckpt["model_state_dict"]
    if not isinstance(state_dict, dict):
        raise ValueError(
            f"Invalid 'model_state_dict' type in {ckpt_path}: expected dict."
        )

    for required_head_key in ("fc.1.weight", "fc.1.bias"):
        if required_head_key not in state_dict:
            raise ValueError(
                f"Checkpoint {ckpt_path} is missing trained binary head parameter "
                f"{required_head_key!r}; refusing to initialize a new head."
            )

    head_weight = state_dict["fc.1.weight"]
    head_bias = state_dict["fc.1.bias"]
    if tuple(head_weight.shape) != (1, 2048) or tuple(head_bias.shape) != (1,):
        raise ValueError(
            f"Incompatible binary classification head shape in {ckpt_path}: "
            f"fc.1.weight={tuple(head_weight.shape)}, fc.1.bias={tuple(head_bias.shape)}; "
            "expected (1, 2048) and (1,)."
        )

    ckpt_config = ckpt.get("config", {})
    resolved_dropout = (
        float(ckpt_config.get("dropout", dropout))
        if isinstance(ckpt_config, dict)
        else float(dropout)
    )
    model = build_resnet50_classifier(pretrained=False, dropout=resolved_dropout)

    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            f"Failed strict architecture compatibility check loading {ckpt_path}: {exc}"
        ) from exc

    restored_weight = model.fc[1].weight.detach().cpu()
    restored_bias = model.fc[1].bias.detach().cpu()
    if not torch.equal(restored_weight, head_weight.detach().cpu()) or not torch.equal(
        restored_bias, head_bias.detach().cpu()
    ):
        raise RuntimeError(
            f"Classification head restoration check failed for {ckpt_path}."
        )

    return model, ckpt, ckpt_sha256


def freeze_backbone(model: nn.Module) -> None:
    """Freeze all backbone layers while keeping the classification head ``fc`` trainable."""
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith("fc.")


def unfreeze_layers(
    model: nn.Module,
    layer_names: Iterable[str] = ("layer3", "layer4"),
) -> None:
    """Unfreeze specified backbone blocks alongside the classification head ``fc``."""
    allowed_prefixes = tuple(f"{layer}." for layer in layer_names) + ("fc.",)
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith(allowed_prefixes)


def set_stage_eval_modes(model: nn.Module) -> None:
    """Keep BatchNorm layers in frozen blocks in eval mode during training."""
    for module in model.modules():
        params = list(module.parameters(recurse=False))
        if params and not any(p.requires_grad for p in params):
            module.eval()


def get_parameter_groups(
    model: nn.Module,
    backbone_lr: float,
    head_lr: float,
) -> list[dict[str, object]]:
    """Build differential LR parameter groups for trainable backbone vs head params."""
    backbone_params = [
        p for name, p in model.named_parameters() if p.requires_grad and not name.startswith("fc.")
    ]
    head_params = [
        p for name, p in model.named_parameters() if p.requires_grad and name.startswith("fc.")
    ]

    groups: list[dict[str, object]] = []
    if backbone_params:
        groups.append({"params": backbone_params, "lr": backbone_lr, "name": "backbone"})
    if head_params:
        groups.append({"params": head_params, "lr": head_lr, "name": "head"})
    return groups
