"""Automated validation tests for DAGM 2007 Class 1 preparation and PyTorch Dataset."""

from __future__ import annotations

import unittest
from pathlib import Path

import torch

from src.data.dataset import (
    DAGMDefectDataset,
    build_transforms,
    create_dataloader,
)
from src.data.prepare_dataset import (
    PROJECT_ROOT,
    parse_labels_file,
    read_manifest_csv,
    stratified_train_val_split,
    validate_prepared_dataset,
)


class TestDAGMDatasetPreparation(unittest.TestCase):
    """Verify extraction, manifests, split isolation, and PyTorch dataset loading."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.project_root = PROJECT_ROOT
        cls.raw_zip = cls.project_root / "data" / "raw" / "Class1.zip"
        cls.raw_class_dir = cls.project_root / "data" / "raw" / "Class1"
        cls.processed_dir = cls.project_root / "data" / "processed"

    def test_archive_and_extracted_directories_exist(self) -> None:
        self.assertTrue(self.raw_zip.is_file(), "Original Class1.zip must remain present.")
        self.assertTrue((self.raw_class_dir / "Train" / "Label" / "Labels.txt").is_file())
        self.assertTrue((self.raw_class_dir / "Test" / "Label" / "Labels.txt").is_file())

        thumbs = [
            p
            for p in self.raw_class_dir.rglob("*")
            if p.is_file() and p.name.lower() == "thumbs.db"
        ]
        self.assertEqual(thumbs, [], "Thumbs.db files must not be extracted.")

        train_imgs = list((self.raw_class_dir / "Train").glob("*.PNG"))
        train_masks = list((self.raw_class_dir / "Train" / "Label").glob("*.PNG"))
        test_imgs = list((self.raw_class_dir / "Test").glob("*.PNG"))
        test_masks = list((self.raw_class_dir / "Test" / "Label").glob("*.PNG"))

        self.assertEqual(len(train_imgs), 575)
        self.assertEqual(len(train_masks), 79)
        self.assertEqual(len(test_imgs), 575)
        self.assertEqual(len(test_masks), 71)

    def test_manifest_counts_and_stratification(self) -> None:
        train_rows = read_manifest_csv(self.processed_dir / "train.csv")
        val_rows = read_manifest_csv(self.processed_dir / "val.csv")
        test_rows = read_manifest_csv(self.processed_dir / "test.csv")

        self.assertEqual(len(train_rows), 460)
        self.assertEqual(len(val_rows), 115)
        self.assertEqual(len(test_rows), 575)

        self.assertEqual(sum(1 for r in train_rows if r["label"] == 0), 397)
        self.assertEqual(sum(1 for r in train_rows if r["label"] == 1), 63)
        self.assertEqual(sum(1 for r in val_rows if r["label"] == 0), 99)
        self.assertEqual(sum(1 for r in val_rows if r["label"] == 1), 16)
        self.assertEqual(sum(1 for r in test_rows if r["label"] == 0), 504)
        self.assertEqual(sum(1 for r in test_rows if r["label"] == 1), 71)

        # Ensure train + val exactly reconstructs official Train.
        self.assertEqual(len(train_rows) + len(val_rows), 575)
        self.assertTrue(all(r["source_split"] == "Train" for r in train_rows))
        self.assertTrue(all(r["source_split"] == "Train" for r in val_rows))
        self.assertTrue(all(r["source_split"] == "Test" for r in test_rows))

    def test_no_split_overlap_and_full_image_validation(self) -> None:
        summary = validate_prepared_dataset(
            project_root=self.project_root,
            raw_class_dir=self.raw_class_dir,
            processed_dir=self.processed_dir,
        )
        self.assertEqual(summary["image_sizes"], [(512, 512)])
        self.assertEqual(summary["image_modes"], ["L"])
        self.assertEqual(summary["mask_sizes"], [(512, 512)])
        self.assertEqual(summary["splits"]["train"]["masks"], 63)
        self.assertEqual(summary["splits"]["val"]["masks"], 16)
        self.assertEqual(summary["splits"]["test"]["masks"], 71)

    def test_stratified_split_is_reproducible(self) -> None:
        train_records = parse_labels_file(
            labels_path=self.raw_class_dir / "Train" / "Label" / "Labels.txt",
            split_dir=self.raw_class_dir / "Train",
            source_split="Train",
            project_root=self.project_root,
        )
        split_a = stratified_train_val_split(train_records, val_ratio=0.2, seed=42)
        split_b = stratified_train_val_split(train_records, val_ratio=0.2, seed=42)
        self.assertEqual(split_a, split_b)

    def test_pytorch_dataset_and_dataloader(self) -> None:
        train_csv = self.processed_dir / "train.csv"
        dataset = DAGMDefectDataset(
            manifest_path=train_csv,
            project_root=self.project_root,
            transform=build_transforms(image_size=224, is_train=False),
            return_mask=True,
            mask_size=(224, 224),
        )
        self.assertEqual(len(dataset), 460)
        self.assertEqual(dataset.class_counts(), {0: 397, 1: 63})
        self.assertAlmostEqual(dataset.compute_pos_weight(), 397 / 63, places=6)

        class_weights = dataset.compute_class_weights()
        self.assertEqual(tuple(class_weights.shape), (2,))
        self.assertGreater(float(class_weights[1]), float(class_weights[0]))

        pos_idx = next(i for i, r in enumerate(dataset.records) if r["label"] == 1)
        neg_idx = next(i for i, r in enumerate(dataset.records) if r["label"] == 0)

        pos_img, pos_label, pos_mask = dataset[pos_idx]
        neg_img, neg_label, neg_mask = dataset[neg_idx]

        self.assertEqual(tuple(pos_img.shape), (3, 224, 224))
        self.assertEqual(pos_label, 1)
        self.assertEqual(tuple(pos_mask.shape), (1, 224, 224))
        self.assertGreater(float(pos_mask.sum()), 0.0)

        self.assertEqual(tuple(neg_img.shape), (3, 224, 224))
        self.assertEqual(neg_label, 0)
        self.assertEqual(tuple(neg_mask.shape), (1, 224, 224))
        self.assertEqual(float(neg_mask.sum()), 0.0)

        loader = create_dataloader(
            manifest_path=train_csv,
            batch_size=16,
            shuffle=False,
            image_size=224,
            is_train=False,
            project_root=self.project_root,
        )
        batch_images, batch_labels = next(iter(loader))
        self.assertEqual(tuple(batch_images.shape), (16, 3, 224, 224))
        self.assertEqual(tuple(batch_labels.shape), (16,))
        self.assertEqual(batch_labels.dtype, torch.int64)


if __name__ == "__main__":
    unittest.main()
