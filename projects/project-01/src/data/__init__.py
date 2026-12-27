"""Dataset preparation and PyTorch Dataset utilities for DAGM 2007 Class 1."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.data.dataset import (
        IMAGENET_MEAN,
        IMAGENET_STD,
        DAGMDefectDataset,
        DefectTransform,
        build_transforms,
        create_dataloader,
    )
    from src.data.prepare_dataset import (
        ALLOWED_DAGM_CLASSES,
        extract_archive,
        extract_class_archive,
        parse_labels_file,
        prepare_dataset,
        prepare_multiclass_dataset,
        stratified_train_val_split,
        validate_dagm_classes,
        validate_prepared_dataset,
    )

__all__ = [
    "ALLOWED_DAGM_CLASSES",
    "DAGMDefectDataset",
    "DefectTransform",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "build_transforms",
    "create_dataloader",
    "extract_archive",
    "extract_class_archive",
    "parse_labels_file",
    "prepare_dataset",
    "prepare_multiclass_dataset",
    "stratified_train_val_split",
    "validate_dagm_classes",
    "validate_prepared_dataset",
]

_DATASET_EXPORTS = {
    "DAGMDefectDataset",
    "DefectTransform",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "build_transforms",
    "create_dataloader",
}
_PREPARE_EXPORTS = {
    "ALLOWED_DAGM_CLASSES",
    "extract_archive",
    "extract_class_archive",
    "parse_labels_file",
    "prepare_dataset",
    "prepare_multiclass_dataset",
    "stratified_train_val_split",
    "validate_dagm_classes",
    "validate_prepared_dataset",
}


def __getattr__(name: str):
    if name in _DATASET_EXPORTS:
        from src.data import dataset

        return getattr(dataset, name)
    if name in _PREPARE_EXPORTS:
        from src.data import prepare_dataset

        return getattr(prepare_dataset, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
