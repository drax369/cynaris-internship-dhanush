"""Unit and smoke tests for Phase 2 ResNet50 training, metrics, and evaluation."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.data.prepare_dataset import PROJECT_ROOT, write_manifest_csv
from src.models.resnet50 import (
    DEFAULT_TORCH_HOME,
    build_resnet50_classifier,
    configure_torch_home,
    freeze_backbone,
    get_parameter_groups,
    set_stage_eval_modes,
    unfreeze_layers,
)
from src.training.evaluate import evaluate_checkpoint
from src.training.metrics import (
    compute_binary_metrics,
    format_metrics_report,
    tune_threshold_f2,
)
from src.training.train import TrainConfig, run_training


def _create_synthetic_dataset(root: Path) -> tuple[Path, Path, Path]:
    """Create tiny synthetic grayscale PNG manifests in a temp directory."""
    img_dir = root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    def make_records(prefix: str, labels: list[int], source_split: str) -> list[dict]:
        rows = []
        for idx, label in enumerate(labels):
            filename = f"{prefix}_{idx:03d}.png"
            arr = np.full((64, 64), 200 if label == 1 else 50, dtype=np.uint8)
            Image.fromarray(arr, mode="L").save(img_dir / filename)
            rows.append(
                {
                    "sample_id": f"{prefix}_{idx:03d}",
                    "label": label,
                    "class_name": "defective" if label == 1 else "non_defective",
                    "image_path": f"images/{filename}",
                    "mask_path": "",
                    "source_split": source_split,
                }
            )
        return rows

    train_csv = root / "train.csv"
    val_csv = root / "val.csv"
    test_csv = root / "test.csv"

    write_manifest_csv(make_records("tr", [0, 0, 0, 0, 1, 1], "Train"), train_csv)
    write_manifest_csv(make_records("va", [0, 0, 0, 1], "Train"), val_csv)
    write_manifest_csv(make_records("te", [0, 0, 1, 1], "Test"), test_csv)
    return train_csv, val_csv, test_csv


class TestMetricsAndThresholdTuning(unittest.TestCase):
    """Pure CPU/NumPy tests for confusion matrix metrics and F2 threshold sweep."""

    def test_binary_metrics_exact_values(self) -> None:
        # 12 samples: TN=6, FP=2, FN=1, TP=3
        y_true = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1]
        y_prob = [0.1, 0.2, 0.3, 0.4, 0.1, 0.2, 0.6, 0.8, 0.3, 0.7, 0.8, 0.9]
        metrics = compute_binary_metrics(y_true, y_prob, threshold=0.5)

        self.assertEqual(metrics["tn"], 6)
        self.assertEqual(metrics["fp"], 2)
        self.assertEqual(metrics["fn"], 1)
        self.assertEqual(metrics["tp"], 3)
        self.assertEqual(metrics["confusion_matrix"], [[6, 2], [1, 3]])
        self.assertAlmostEqual(metrics["accuracy"], 9 / 12)
        self.assertAlmostEqual(metrics["precision"], 3 / 5)
        self.assertAlmostEqual(metrics["recall"], 3 / 4)
        self.assertAlmostEqual(metrics["fnr"], 1 / 4)
        self.assertAlmostEqual(metrics["f1"], (2 * 0.6 * 0.75) / (0.6 + 0.75))
        self.assertAlmostEqual(metrics["f2"], 15 / 21)

        report = format_metrics_report(metrics, title="Check")
        self.assertIn("Precision", report)
        self.assertIn("Confusion Matrix", report)

    def test_tune_threshold_f2_sweep_and_recall_tie_break(self) -> None:
        # 6 positives (4 at 0.8, 2 at 0.5) and 12 negatives (at 0.5):
        # - For threshold <= 0.50: TP=6, FN=0, FP=12 -> F2 = 30/42 = 5/7, Recall = 1.0
        # - For 0.51 <= threshold <= 0.80: TP=4, FN=2, FP=0 -> F2 = 20/28 = 5/7, Recall = 4/6
        # Tie-breaking must prefer higher recall (threshold <= 0.50).
        y_true = [1] * 6 + [0] * 12
        y_prob = [0.8] * 4 + [0.5] * 2 + [0.5] * 12

        result = tune_threshold_f2(
            y_true, y_prob, min_threshold=0.01, max_threshold=0.99, step=0.01
        )
        self.assertEqual(len(result["sweep"]), 99)
        self.assertAlmostEqual(result["sweep"][0]["threshold"], 0.01)
        self.assertAlmostEqual(result["sweep"][-1]["threshold"], 0.99)
        self.assertAlmostEqual(result["best_metrics"]["f2"], 5 / 7, places=9)
        self.assertAlmostEqual(result["best_metrics"]["recall"], 1.0, places=9)
        self.assertLessEqual(result["best_threshold"], 0.50)


class TestResNet50Architecture(unittest.TestCase):
    """Architecture, layer freezing, and TORCH_HOME tests without downloading weights."""

    def test_torch_home_default_inside_project(self) -> None:
        self.assertEqual(DEFAULT_TORCH_HOME, PROJECT_ROOT / ".cache" / "torch")
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / ".cache" / "torch"
            prev_env = os.environ.get("TORCH_HOME")
            prev_hub = torch.hub.get_dir()
            try:
                resolved = configure_torch_home(cache_dir)
                self.assertTrue(resolved.is_dir())
                self.assertEqual(os.environ["TORCH_HOME"], str(resolved))
                self.assertEqual(Path(torch.hub.get_dir()), resolved / "hub")
            finally:
                if prev_env is None:
                    os.environ.pop("TORCH_HOME", None)
                else:
                    os.environ["TORCH_HOME"] = prev_env
                torch.hub.set_dir(prev_hub)

    def test_resnet50_head_and_stage_freezing(self) -> None:
        model = build_resnet50_classifier(pretrained=False, dropout=0.3)
        x = torch.randn(2, 3, 224, 224)
        out = model(x)
        self.assertEqual(tuple(out.shape), (2, 1))

        freeze_backbone(model)
        for name, param in model.named_parameters():
            if name.startswith("fc."):
                self.assertTrue(param.requires_grad, f"Expected {name} trainable during warmup")
            else:
                self.assertFalse(param.requires_grad, f"Expected {name} frozen during warmup")

        unfreeze_layers(model, ("layer3", "layer4"))
        for name, param in model.named_parameters():
            if name.startswith(("layer3.", "layer4.", "fc.")):
                self.assertTrue(param.requires_grad, f"Expected {name} trainable in stage 2")
            else:
                self.assertFalse(param.requires_grad, f"Expected {name} still frozen in stage 2")

        groups = get_parameter_groups(model, backbone_lr=1e-4, head_lr=5e-4)
        self.assertEqual(len(groups), 2)
        self.assertEqual(groups[0]["lr"], 1e-4)
        self.assertEqual(groups[1]["lr"], 5e-4)

        model.train()
        set_stage_eval_modes(model)
        self.assertFalse(model.bn1.training)
        self.assertFalse(model.layer1[0].bn1.training)
        self.assertTrue(model.layer3[0].bn1.training)
        self.assertTrue(model.fc[0].training)


class TestTrainingIsolationAndCPUSmoke(unittest.TestCase):
    """CPU-only smoke tests and strict test.csv isolation guards."""

    def test_train_rejects_test_csv_and_evaluate_requires_explicit_test_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_csv, val_csv, test_csv = _create_synthetic_dataset(root)

            bad_cfg = TrainConfig(
                project_root=root,
                train_manifest=train_csv,
                val_manifest=test_csv,
                checkpoint_dir=root / "ckpt",
                pretrained=False,
                use_amp=False,
                device="cpu",
            )
            with self.assertRaises(ValueError):
                run_training(bad_cfg)

            # Run tiny CPU training on train_csv/val_csv only.
            cfg = TrainConfig(
                project_root=root,
                train_manifest=train_csv,
                val_manifest=val_csv,
                checkpoint_dir=root / "ckpt",
                image_size=224,
                batch_size=4,
                grad_accum_steps=2,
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

            self.assertEqual(summary["device"], "cpu")
            self.assertFalse(summary["amp_enabled"])
            self.assertAlmostEqual(summary["pos_weight"], 4 / 2, places=6)
            self.assertEqual(len(summary["history"]), 2)
            self.assertEqual(summary["history"][0]["stage"], "warmup")
            self.assertEqual(summary["history"][1]["stage"], "finetune")
            self.assertGreaterEqual(summary["best_threshold"], 0.01)
            self.assertLessEqual(summary["best_threshold"], 0.99)

            ckpt_path = root / "ckpt" / "best_resnet50.pt"
            history_path = root / "ckpt" / "training_history.json"
            self.assertTrue(ckpt_path.is_file())
            self.assertTrue(history_path.is_file())
            loaded_hist = json.loads(history_path.read_text(encoding="utf-8"))
            self.assertIn("val_metrics_tuned", loaded_hist)
            self.assertIn("confusion_matrix", loaded_hist["val_metrics_tuned"])

            # Guard: split="val" must refuse an explicit test.csv manifest path.
            with self.assertRaises(ValueError):
                evaluate_checkpoint(
                    checkpoint_path=ckpt_path,
                    split="val",
                    manifest_path=test_csv,
                    project_root=root,
                    num_workers=0,
                    use_amp=False,
                    device_name="cpu",
                )

            # Explicit split="test" works on CPU.
            test_report = evaluate_checkpoint(
                checkpoint_path=ckpt_path,
                split="test",
                manifest_path=test_csv,
                project_root=root,
                num_workers=0,
                use_amp=False,
                device_name="cpu",
            )
            self.assertEqual(test_report["split"], "test")
            self.assertIn("f2", test_report["metrics_at_threshold"])
            self.assertIn("fnr", test_report["metrics_at_threshold"])


@unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU not available")
class TestCUDAAMPSmoke(unittest.TestCase):
    """Independent CUDA mixed-precision smoke test (no weight download)."""

    def test_cuda_amp_smoke_training_and_eval(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_csv, val_csv, _ = _create_synthetic_dataset(root)
            cfg = TrainConfig(
                project_root=root,
                train_manifest=train_csv,
                val_manifest=val_csv,
                checkpoint_dir=root / "ckpt_cuda",
                image_size=224,
                batch_size=4,
                grad_accum_steps=2,
                epochs=2,
                warmup_epochs=1,
                patience=5,
                seed=42,
                num_workers=0,
                use_amp=True,
                pretrained=False,
                device="cuda",
            )
            summary = run_training(cfg)
            self.assertEqual(summary["device"], "cuda")
            self.assertTrue(summary["amp_enabled"])
            self.assertTrue((root / "ckpt_cuda" / "best_resnet50.pt").is_file())

            val_report = evaluate_checkpoint(
                checkpoint_path=root / "ckpt_cuda" / "best_resnet50.pt",
                split="val",
                manifest_path=val_csv,
                project_root=root,
                num_workers=0,
                use_amp=True,
                device_name="cuda",
            )
            self.assertEqual(val_report["split"], "val")


if __name__ == "__main__":
    unittest.main()
