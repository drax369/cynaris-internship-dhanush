"""Synthetic-fixture tests for DAGM Classes 1-6 pipeline, stratification, and metrics."""

from __future__ import annotations

import io
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from src.data.dataset import DAGMDefectDataset
from src.data.prepare_dataset import (
    ALLOWED_DAGM_CLASSES,
    PROJECT_ROOT,
    prepare_multiclass_dataset,
    read_manifest_csv,
    validate_dagm_classes,
    validate_prepared_dataset,
)
from src.training.evaluate import evaluate_checkpoint
from src.training.metrics import compute_per_class_metrics, format_per_class_report
from src.training.train import TrainConfig, run_training


def _png_bytes(size: tuple[int, int] = (64, 64), fill: int = 80) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.full(size, fill, dtype=np.uint8), mode="L").save(buf, format="PNG")
    return buf.getvalue()


def _write_synthetic_class_zip(
    zip_path: Path,
    class_id: int,
    header: str,
    wrapped: bool = True,
    train_neg: int = 8,
    train_pos: int = 2,
    test_neg: int = 4,
    test_pos: int = 1,
    include_thumbs: bool = True,
) -> None:
    """Create a synthetic DAGM-format archive with identical raw IDs across classes."""
    prefix = f"Class{class_id}/" if wrapped else ""
    img_bytes = _png_bytes(fill=60 + class_id * 10)
    mask_bytes = _png_bytes(fill=255)

    with zipfile.ZipFile(zip_path, "w") as zf:
        for split_name, n_neg, n_pos, start_id in (
            ("Train", train_neg, train_pos, 1),
            ("Test", test_neg, test_pos, 501),
        ):
            lines = [header]
            for offset in range(n_neg + n_pos):
                idx = start_id + offset
                sample_id = f"{idx:04d}"
                img_name = f"{sample_id}.PNG"
                zf.writestr(f"{prefix}{split_name}/{img_name}", img_bytes)
                if offset < n_neg:
                    lines.append(f"{sample_id}\t0\t{img_name}\t0\t0\t")
                else:
                    mask_name = f"{sample_id}_label.PNG"
                    zf.writestr(f"{prefix}{split_name}/Label/{mask_name}", mask_bytes)
                    lines.append(f"{sample_id}\t1\t{img_name}\t0\t{mask_name}")
            zf.writestr(f"{prefix}{split_name}/Label/Labels.txt", "\n".join(lines) + "\n")
            if include_thumbs:
                zf.writestr(f"{prefix}{split_name}/Thumbs.db", b"thumbs")
                zf.writestr(f"{prefix}{split_name}/Label/Thumbs.db", b"thumbs")


class TestMulticlassPipeline(unittest.TestCase):
    """Verify DAGM Classes 1-6 prep, isolation, rejection of 7-10, and per-class metrics."""

    def test_classes_7_to_10_rejected(self) -> None:
        self.assertEqual(validate_dagm_classes([1, 2, 3, 4, 5, 6]), ALLOWED_DAGM_CLASSES)
        for bad in (0, 7, 8, 9, 10, 11):
            with self.assertRaises(ValueError):
                validate_dagm_classes([1, bad])
        with self.assertRaises(ValueError):
            validate_dagm_classes([])

    def test_all_six_classes_headers_unique_ids_stratification_and_archive_variants(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_dir = root / "data" / "raw"
            processed_dir = root / "data" / "processed" / "dagm_1_6"
            raw_dir.mkdir(parents=True, exist_ok=True)

            # Mix wrapped ClassK/ archives (Classes 1, 3, 5) and flat Train/Test archives (Classes 2, 4, 6),
            # using class-specific headers ("1".."6") and identical raw IDs (0001..0010, 0501..0505).
            for class_id in range(1, 7):
                _write_synthetic_class_zip(
                    zip_path=raw_dir / f"Class{class_id}.zip",
                    class_id=class_id,
                    header=str(class_id),
                    wrapped=(class_id % 2 == 1),
                    train_neg=8,
                    train_pos=5,
                    test_neg=4,
                    test_pos=2,
                )

            result = prepare_multiclass_dataset(
                classes=(1, 2, 3, 4, 5, 6),
                project_root=root,
                raw_dir=raw_dir,
                processed_dir=processed_dir,
                val_ratio=0.2,
                seed=42,
            )

            val_summary = result["validation"]
            # Total Train per class = 13 (8 neg, 5 pos) -> 6 classes = 78 total.
            # Per class 20% val: round(8*0.2)=2 neg, round(5*0.2)=1 pos -> 3 val, 10 train per class.
            self.assertEqual(val_summary["splits"]["train"]["total"], 60)
            self.assertEqual(val_summary["splits"]["val"]["total"], 18)
            self.assertEqual(val_summary["splits"]["test"]["total"], 36)

            train_rows = read_manifest_csv(processed_dir / "train.csv")
            val_rows = read_manifest_csv(processed_dir / "val.csv")
            test_rows = read_manifest_csv(processed_dir / "test.csv")

            # Verify globally unique sample_ids even when raw IDs collide across classes.
            all_ids = [r["sample_id"] for r in train_rows + val_rows + test_rows]
            self.assertEqual(len(all_ids), len(set(all_ids)))
            self.assertTrue(any(r["sample_id"] == "Class1_0001" for r in train_rows + val_rows))
            self.assertTrue(any(r["sample_id"] == "Class6_0001" for r in train_rows + val_rows))

            # Verify per-class stratification across all 6 classes.
            for class_id in range(1, 7):
                cls_name = f"Class{class_id}"
                self.assertEqual(
                    val_summary["per_class"]["train"][cls_name],
                    {"total": 10, "non_defective": 6, "defective": 4, "masks": 4},
                )
                self.assertEqual(
                    val_summary["per_class"]["val"][cls_name],
                    {"total": 3, "non_defective": 2, "defective": 1, "masks": 1},
                )
                self.assertEqual(
                    val_summary["per_class"]["test"][cls_name],
                    {"total": 6, "non_defective": 4, "defective": 2, "masks": 2},
                )

            # Verify dataset class_breakdown helper.
            train_ds = DAGMDefectDataset(processed_dir / "train.csv", project_root=root)
            self.assertEqual(train_ds.class_breakdown()["Class4"], {0: 6, 1: 4})

            # Verify Thumbs.db were ignored everywhere.
            self.assertEqual(
                [p for p in raw_dir.rglob("*") if p.is_file() and p.name.lower() == "thumbs.db"],
                [],
            )

    def test_bundle_zip_and_disallowed_class_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_dir = root / "data" / "raw"
            processed_dir = root / "data" / "processed" / "dagm_bundle"
            raw_dir.mkdir(parents=True, exist_ok=True)
            bundle = raw_dir / "dagm_bundle.zip"

            # Bundle archive containing Class1, Class2, and a disallowed Class7.
            with zipfile.ZipFile(bundle, "w") as zf:
                for class_id in (1, 2, 7):
                    sub = root / f"tmp_c{class_id}.zip"
                    _write_synthetic_class_zip(sub, class_id=class_id, header="1", wrapped=True)
                    with zipfile.ZipFile(sub, "r") as sub_zf:
                        for info in sub_zf.infolist():
                            zf.writestr(info.filename, sub_zf.read(info.filename))

            result = prepare_multiclass_dataset(
                classes=(1, 2),
                project_root=root,
                raw_dir=raw_dir,
                processed_dir=processed_dir,
                bundle_zip=bundle,
                val_ratio=0.2,
                seed=42,
            )
            self.assertFalse((raw_dir / "Class7").exists())
            self.assertEqual(sorted(result["validation"]["per_class"]["train"]), ["Class1", "Class2"])

            # Verify validate_prepared_dataset rejects Class7 rows in a manifest.
            rows = read_manifest_csv(processed_dir / "train.csv")
            rows[0]["dagm_class"] = "Class7"
            from src.data.prepare_dataset import write_manifest_csv

            write_manifest_csv(rows, processed_dir / "train.csv")
            with self.assertRaises(AssertionError):
                validate_prepared_dataset(
                    project_root=root,
                    processed_dir=processed_dir,
                    expected_classes=(1, 2),
                )

    def test_backward_compatibility_with_existing_class1_manifests(self) -> None:
        train_rows = read_manifest_csv(PROJECT_ROOT / "data" / "processed" / "train.csv")
        self.assertEqual(len(train_rows), 460)
        self.assertEqual(train_rows[0]["dagm_class"], "Class1")
        ds = DAGMDefectDataset(
            PROJECT_ROOT / "data" / "processed" / "train.csv", project_root=PROJECT_ROOT
        )
        self.assertEqual(ds.class_breakdown(), {"Class1": {0: 397, 1: 63}})

    def test_per_class_metrics_and_multiclass_cpu_training_isolation(self) -> None:
        per_cls = compute_per_class_metrics(
            y_true=[0, 1, 0, 1],
            y_prob=[0.1, 0.9, 0.2, 0.2],
            dagm_classes=["Class1", "Class1", "Class2", "Class2"],
            threshold=0.5,
        )
        self.assertEqual(per_cls["Class1"]["recall"], 1.0)
        self.assertEqual(per_cls["Class2"]["recall"], 0.0)
        self.assertEqual(per_cls["Class2"]["fnr"], 1.0)
        report = format_per_class_report(per_cls)
        self.assertIn("Class1", report)
        self.assertIn("Class2", report)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_dir = root / "data" / "raw"
            processed_dir = root / "data" / "processed" / "dagm_1_6"
            ckpt_dir = root / "checkpoints" / "dagm_1_6"
            raw_dir.mkdir(parents=True, exist_ok=True)
            for class_id in (1, 2):
                _write_synthetic_class_zip(
                    raw_dir / f"Class{class_id}.zip",
                    class_id=class_id,
                    header=str(class_id),
                    wrapped=True,
                    train_neg=4,
                    train_pos=2,
                    test_neg=2,
                    test_pos=1,
                )

            prepare_multiclass_dataset(
                classes=(1, 2),
                project_root=root,
                raw_dir=raw_dir,
                processed_dir=processed_dir,
                val_ratio=0.25,
                seed=42,
            )

            cfg = TrainConfig(
                project_root=root,
                train_manifest=processed_dir / "train.csv",
                val_manifest=processed_dir / "val.csv",
                checkpoint_dir=ckpt_dir,
                image_size=224,
                batch_size=4,
                grad_accum_steps=1,
                epochs=2,
                warmup_epochs=1,
                patience=5,
                seed=42,
                num_workers=0,
                use_amp=False,
                pretrained=False,
                device="cpu",
            )
            summary = run_training(cfg)
            self.assertEqual(sorted(summary["val_per_class_tuned"].keys()), ["Class1", "Class2"])

            # Verify evaluate_checkpoint refuses test.csv without --split test.
            with self.assertRaises(ValueError):
                evaluate_checkpoint(
                    checkpoint_path=ckpt_dir / "best_resnet50.pt",
                    split="val",
                    manifest_path=processed_dir / "test.csv",
                    project_root=root,
                    num_workers=0,
                    use_amp=False,
                    device_name="cpu",
                )

            test_report = evaluate_checkpoint(
                checkpoint_path=ckpt_dir / "best_resnet50.pt",
                split="test",
                manifest_path=processed_dir / "test.csv",
                project_root=root,
                num_workers=0,
                use_amp=False,
                device_name="cpu",
                output_json=ckpt_dir / "test_evaluation.json",
            )
            self.assertEqual(
                sorted(test_report["per_class_at_threshold"].keys()), ["Class1", "Class2"]
            )


if __name__ == "__main__":
    unittest.main()
