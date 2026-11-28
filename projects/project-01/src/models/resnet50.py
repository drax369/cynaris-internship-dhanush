"""ResNet50 transfer learning classifier for binary garment defect detection."""

from __future__ import annotations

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
