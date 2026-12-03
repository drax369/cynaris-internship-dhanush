"""Reusable PyTorch Dataset, joint image/mask transforms, and DataLoader utilities."""

from __future__ import annotations

import random
from collections import Counter
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from src.data.prepare_dataset import PROJECT_ROOT, read_manifest_csv

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class DefectTransform:
    """Deterministic eval transform or conservative joint image/mask train augmentation.

    Supports both single-image calls ``transform(image)`` and paired calls
    ``transform(image, mask)`` so geometric operations remain spatially aligned.
    """

    supports_mask = True

    def __init__(
        self,
        image_size: int = 224,
        is_train: bool = False,
        hflip_prob: float = 0.5,
        vflip_prob: float = 0.5,
        rotate_90: bool = True,
        brightness: float = 0.10,
        contrast: float = 0.10,
        jitter_prob: float = 0.5,
        mean: tuple[float, ...] = IMAGENET_MEAN,
        std: tuple[float, ...] = IMAGENET_STD,
    ) -> None:
        self.image_size = image_size
        self.is_train = is_train
        self.hflip_prob = hflip_prob
        self.vflip_prob = vflip_prob
        self.rotate_90 = rotate_90
        self.brightness = brightness
        self.contrast = contrast
        self.jitter_prob = jitter_prob
        self.mean = mean
        self.std = std
        self._color_jitter = (
            transforms.ColorJitter(brightness=brightness, contrast=contrast)
            if (brightness > 0.0 or contrast > 0.0)
            else None
        )

    def _mask_to_tensor(self, mask: Image.Image) -> torch.Tensor:
        mask_arr = (np.asarray(mask, dtype=np.float32) > 0).astype(np.float32)
        return torch.from_numpy(mask_arr).unsqueeze(0)

    def transform_pair(
        self,
        image: Image.Image,
        mask: Image.Image | None = None,
        mask_size: tuple[int, int] | None = None,
    ):
        """Apply synchronized geometric transforms to image/mask and photometric jitter to image."""
        target_img_hw = (self.image_size, self.image_size)
        image_out = TF.resize(
            image, target_img_hw, interpolation=InterpolationMode.BILINEAR
        )

        mask_out: Image.Image | None = None
        if mask is not None:
            target_mask_hw = (
                (mask_size[1], mask_size[0]) if mask_size is not None else target_img_hw
            )
            mask_out = TF.resize(
                mask, target_mask_hw, interpolation=InterpolationMode.NEAREST
            )

        if self.is_train:
            if random.random() < self.hflip_prob:
                image_out = TF.hflip(image_out)
                if mask_out is not None:
                    mask_out = TF.hflip(mask_out)

            if random.random() < self.vflip_prob:
                image_out = TF.vflip(image_out)
                if mask_out is not None:
                    mask_out = TF.vflip(mask_out)

            if self.rotate_90:
                angle = random.choice((0, 90, 180, 270))
                if angle != 0:
                    image_out = TF.rotate(image_out, angle)
                    if mask_out is not None:
                        mask_out = TF.rotate(mask_out, angle)

            if self._color_jitter is not None and random.random() < self.jitter_prob:
                image_out = self._color_jitter(image_out)

        image_tensor = TF.normalize(TF.to_tensor(image_out), self.mean, self.std)
        if mask_out is not None:
            return image_tensor, self._mask_to_tensor(mask_out)
        return image_tensor

    def __call__(self, image: Image.Image, mask: Image.Image | None = None):
        return self.transform_pair(image=image, mask=mask)


def build_transforms(
    image_size: int = 224,
    is_train: bool = False,
    hflip_prob: float = 0.5,
    vflip_prob: float = 0.5,
    rotate_90: bool = True,
    brightness: float = 0.10,
    contrast: float = 0.10,
    jitter_prob: float = 0.5,
    mean: tuple[float, ...] = IMAGENET_MEAN,
    std: tuple[float, ...] = IMAGENET_STD,
) -> DefectTransform:
    """Build ResNet50-compatible transforms with conservative train-only augmentation."""
    return DefectTransform(
        image_size=image_size,
        is_train=is_train,
        hflip_prob=hflip_prob,
        vflip_prob=vflip_prob,
        rotate_90=rotate_90,
        brightness=brightness,
        contrast=contrast,
        jitter_prob=jitter_prob,
        mean=mean,
        std=std,
    )


class DAGMDefectDataset(Dataset):
    """PyTorch Dataset backed by a prepared manifest CSV (train, val, or test)."""

    def __init__(
        self,
        manifest_path: str | Path,
        project_root: str | Path = PROJECT_ROOT,
        transform: Callable | None = None,
        convert_rgb: bool = True,
        return_mask: bool = False,
        mask_size: tuple[int, int] | None = None,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.project_root = Path(project_root)
        self.transform = transform
        self.convert_rgb = convert_rgb
        self.return_mask = return_mask
        self.mask_size = mask_size
        self.records = read_manifest_csv(self.manifest_path)

    def __len__(self) -> int:
        return len(self.records)

    @property
    def labels(self) -> list[int]:
        return [int(r["label"]) for r in self.records]

    @property
    def dagm_classes(self) -> list[str]:
        return [str(r.get("dagm_class", "")) for r in self.records]

    def class_counts(self) -> dict[int, int]:
        counts = Counter(self.labels)
        return {0: counts.get(0, 0), 1: counts.get(1, 0)}

    def class_breakdown(self) -> dict[str, dict[int, int]]:
        """Return per-``dagm_class`` counts of non-defective (0) and defective (1) rows."""
        breakdown: dict[str, dict[int, int]] = {}
        for record in self.records:
            cls_name = str(record.get("dagm_class", "")) or "unknown"
            bucket = breakdown.setdefault(cls_name, {0: 0, 1: 0})
            bucket[int(record["label"])] += 1
        return dict(sorted(breakdown.items()))

    def compute_pos_weight(self) -> float:
        """Return ``num_negative / num_positive`` for ``BCEWithLogitsLoss``."""
        counts = self.class_counts()
        if counts[1] == 0:
            raise ValueError("Cannot compute pos_weight with zero positive samples.")
        return counts[0] / counts[1]

    def compute_class_weights(self) -> torch.Tensor:
        """Return inverse-frequency balanced weights for 2-class CrossEntropyLoss."""
        counts = self.class_counts()
        total = counts[0] + counts[1]
        if counts[0] == 0 or counts[1] == 0:
            raise ValueError("Cannot compute balanced class weights with an empty class.")
        return torch.tensor(
            [total / (2.0 * counts[0]), total / (2.0 * counts[1])],
            dtype=torch.float32,
        )

    def _load_mask_pil(
        self, record: dict[str, str | int], fallback_size: tuple[int, int]
    ) -> Image.Image:
        mask_rel = str(record["mask_path"])
        if not mask_rel:
            return Image.new("L", fallback_size, 0)
        mask_abs = self.project_root / mask_rel
        with Image.open(mask_abs) as mask_img:
            return mask_img.convert("L")

    def _load_mask(
        self, record: dict[str, str | int], fallback_size: tuple[int, int]
    ) -> torch.Tensor:
        target_size = self.mask_size or fallback_size
        mask_rel = str(record["mask_path"])
        if not mask_rel:
            return torch.zeros((1, target_size[1], target_size[0]), dtype=torch.float32)

        mask_abs = self.project_root / mask_rel
        with Image.open(mask_abs) as mask_img:
            mask = mask_img.convert("L")
            if mask.size != target_size:
                mask = mask.resize(target_size, resample=Image.NEAREST)
            mask_arr = (np.asarray(mask, dtype=np.float32) > 0).astype(np.float32)
        return torch.from_numpy(mask_arr).unsqueeze(0)

    def __getitem__(self, index: int):
        record = self.records[index]
        img_abs = self.project_root / str(record["image_path"])
        label = int(record["label"])

        with Image.open(img_abs) as img:
            original_size = img.size
            image = img.convert("RGB") if self.convert_rgb else img.copy()

        if self.return_mask and getattr(self.transform, "supports_mask", False):
            mask_pil = self._load_mask_pil(record, fallback_size=original_size)
            if hasattr(self.transform, "transform_pair"):
                image, mask = self.transform.transform_pair(
                    image=image, mask=mask_pil, mask_size=self.mask_size
                )
            else:
                image, mask = self.transform(image, mask_pil)
            return image, label, mask

        if self.transform is not None:
            image = self.transform(image)

        if self.return_mask:
            mask = self._load_mask(record, fallback_size=original_size)
            return image, label, mask
        return image, label


def create_dataloader(
    manifest_path: str | Path,
    batch_size: int = 32,
    shuffle: bool = False,
    num_workers: int = 0,
    pin_memory: bool = False,
    image_size: int = 224,
    is_train: bool = False,
    transform: Callable | None = None,
    project_root: str | Path = PROJECT_ROOT,
) -> DataLoader:
    """Create a DataLoader from a manifest CSV with default ResNet50 transforms."""
    resolved_transform = (
        transform
        if transform is not None
        else build_transforms(image_size=image_size, is_train=is_train)
    )
    dataset = DAGMDefectDataset(
        manifest_path=manifest_path,
        project_root=project_root,
        transform=resolved_transform,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
