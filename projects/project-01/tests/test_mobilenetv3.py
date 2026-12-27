"""Unit and tiny-fixture tests for MobileNetV3-Small training and FP16 export."""

from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from src.data.dataset import DAGMDefectDataset, build_transforms
from src.data.prepare_dataset import PROJECT_ROOT, write_manifest_csv
from src.models.mobilenetv3 import (
    DEFAULT_MOBILENET_OUTPUT_DIR,
    MOBILENET_ARCH,
    assert_safe_mobilenet_output_dir,
    build_mobilenetv3_small_classifier,
    classify_mobilenet_state_dict_roles,
    export_mobilenet_fp16,
    export_mobilenet_fp32,
    export_mobilenet_selective_fp32,
    freeze_mobilenet_backbone,
    load_mobilenet_checkpoint,
    load_mobilenet_fp32_weights_only,
    load_mobilenet_selective_checkpoint,
    run_selective_inference,
    unfreeze_mobilenet_tail,
    verify_selective_module_dtypes,
)
from src.models.resnet50 import build_resnet50_classifier
from src.training.train_mobilenetv3 import (
    MOBILENET_CHECKPOINT_NAME,
    MOBILENET_CONFIG_NAME,
    MOBILENET_HISTORY_NAME,
    MOBILENET_THRESHOLD_ANALYSIS_NAME,
    MobileNetV3TrainConfig,
    _seed_dataloader_worker,
    evaluate_mobilenet,
    run_mobilenet_training,
    validate_mobilenet_manifests,
)


def _create_tiny_fixture(root: Path) -> tuple[Path, Path, Path]:
    img_dir = root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    def make_rows(prefix: str, items: list[tuple[str, int]], source_split: str) -> list[dict]:
        rows = []
        for idx, (cls_name, label) in enumerate(items):
            fname = f"{prefix}_{cls_name}_{idx:02d}.png"
            arr = np.full((64, 64), 215 if label == 1 else 40, dtype=np.uint8)
            Image.fromarray(arr, mode="L").save(img_dir / fname)
            rows.append(
                {
                    "sample_id": f"{cls_name}_{prefix}_{idx:02d}",
                    "dagm_class": cls_name,
                    "label": label,
                    "class_name": "defective" if label == 1 else "non_defective",
                    "image_path": f"images/{fname}",
                    "mask_path": "",
                    "source_split": source_split,
                }
            )
        return rows

    train_csv = root / "train.csv"
    val_csv = root / "val.csv"
    test_csv = root / "test.csv"

    write_manifest_csv(
        make_rows(
            "tr",
            [("Class1", 0), ("Class1", 0), ("Class1", 1), ("Class5", 0), ("Class5", 0), ("Class5", 1)],
            "Train",
        ),
        train_csv,
    )
    write_manifest_csv(
        make_rows(
            "va",
            [("Class1", 0), ("Class1", 1), ("Class5", 0), ("Class5", 1)],
            "Train",
        ),
        val_csv,
    )
    write_manifest_csv(
        make_rows(
            "te",
            [("Class1", 0), ("Class1", 1), ("Class5", 0), ("Class5", 1)],
            "Test",
        ),
        test_csv,
    )
    return train_csv, val_csv, test_csv


class TestMobileNetV3ModelAndGuards(unittest.TestCase):
    """Verify MobileNetV3-Small output shape, offline build, round trip, and guards."""

    def test_output_shape_and_preprocessing_compatibility(self) -> None:
        model = build_mobilenetv3_small_classifier(pretrained=False, dropout=0.2).eval()
        tf = build_transforms(image_size=224, is_train=False)
        pil_img = Image.fromarray(np.full((64, 64), 120, dtype=np.uint8), mode="L").convert("RGB")
        tensor_single = tf(pil_img).unsqueeze(0)
        tensor_batch = tensor_single.repeat(4, 1, 1, 1)

        with torch.inference_mode():
            out_single = model(tensor_single)
            out_batch = model(tensor_batch)

        self.assertEqual(tuple(out_single.shape), (1, 1))
        self.assertEqual(tuple(out_batch.shape), (4, 1))

    def test_pretrained_false_works_without_downloads(self) -> None:
        with patch("torch.hub.load_state_dict_from_url") as mock_download:
            model = build_mobilenetv3_small_classifier(pretrained=False)
        mock_download.assert_not_called()
        self.assertEqual(tuple(model.classifier[3].weight.shape), (1, 1024))

        freeze_mobilenet_backbone(model)
        self.assertTrue(any(p.requires_grad for p in model.classifier.parameters()))
        self.assertTrue(all(not p.requires_grad for p in model.features.parameters()))

        unfreeze_mobilenet_tail(model, from_block=9)
        self.assertTrue(all(not p.requires_grad for p in model.features[0].parameters()))
        self.assertTrue(any(p.requires_grad for p in model.features[9].parameters()))

    def test_strict_state_dict_save_load_round_trip(self) -> None:
        torch.manual_seed(11)
        model = build_mobilenetv3_small_classifier(pretrained=False, dropout=0.25).eval()
        sample = torch.randn(3, 3, 224, 224)
        with torch.inference_mode():
            expected_logits = model(sample)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt_path = root / "mobilenet_roundtrip.pt"
            torch.save(
                {
                    "architecture": MOBILENET_ARCH,
                    "epoch": 2,
                    "model_state_dict": model.state_dict(),
                    "config": {"dropout": 0.25, "image_size": 224},
                },
                ckpt_path,
            )
            reloaded, meta, _ = load_mobilenet_checkpoint(ckpt_path)
            reloaded.eval()
            self.assertEqual(meta["epoch"], 2)
            for key, tensor in model.state_dict().items():
                self.assertTrue(torch.equal(reloaded.state_dict()[key], tensor))
            with torch.inference_mode():
                actual_logits = reloaded(sample)
            self.assertTrue(torch.allclose(expected_logits, actual_logits, atol=1e-6))

            # Reject ResNet50 state_dict
            resnet_ckpt = root / "resnet.pt"
            torch.save(
                {"model_state_dict": build_resnet50_classifier(pretrained=False).state_dict()},
                resnet_ckpt,
            )
            with self.assertRaises(ValueError):
                load_mobilenet_checkpoint(resnet_ckpt)

    def test_output_directory_restricted_to_mobilenetv3_small(self) -> None:
        self.assertEqual(
            DEFAULT_MOBILENET_OUTPUT_DIR, PROJECT_ROOT / "checkpoints" / "mobilenetv3_small"
        )
        assert_safe_mobilenet_output_dir(PROJECT_ROOT / "checkpoints" / "mobilenetv3_small")
        assert_safe_mobilenet_output_dir(
            PROJECT_ROOT / "checkpoints" / "mobilenetv3_small" / "trial_01"
        )

        for disallowed in (
            PROJECT_ROOT / "checkpoints",
            PROJECT_ROOT / "checkpoints" / "dagm_1_6",
            PROJECT_ROOT / "checkpoints" / "week3_recall",
            PROJECT_ROOT / "checkpoints" / "week3_recall" / "nested",
            PROJECT_ROOT / "checkpoints" / "other_model",
            PROJECT_ROOT / "docs",
        ):
            with self.assertRaises(ValueError):
                assert_safe_mobilenet_output_dir(disallowed)

        # Training config rejects disallowed output dirs too
        with self.assertRaises(ValueError):
            MobileNetV3TrainConfig(output_dir=PROJECT_ROOT / "checkpoints" / "week3_recall")

    def test_config_and_manifest_validation_reject_test_and_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_csv, val_csv, test_csv = _create_tiny_fixture(root)
            out_dir = root / "checkpoints" / "mobilenetv3_small"

            # Config cannot point to protected test manifest
            with self.assertRaises(ValueError):
                MobileNetV3TrainConfig(
                    project_root=root,
                    train_manifest=test_csv,
                    val_manifest=val_csv,
                    output_dir=out_dir,
                )
            with self.assertRaises(ValueError):
                MobileNetV3TrainConfig(
                    project_root=root,
                    train_manifest=train_csv,
                    val_manifest=test_csv,
                    output_dir=out_dir,
                )

            # Manifest containing source_split='Test' rejected even if filename isn't test.csv
            leaked_test_name = root / "sneaky_val.csv"
            leaked_test_name.write_text(test_csv.read_text(encoding="utf-8"), encoding="utf-8")
            tr_ds = DAGMDefectDataset(train_csv, project_root=root)
            bad_val_ds = DAGMDefectDataset(leaked_test_name, project_root=root)
            with self.assertRaises(ValueError):
                validate_mobilenet_manifests(tr_ds, bad_val_ds, train_csv, leaked_test_name)

            # Overlapping sample_id / image_path between train and val raises ValueError
            overlap_val = root / "overlap_val.csv"
            overlap_val.write_text(train_csv.read_text(encoding="utf-8"), encoding="utf-8")
            overlap_ds = DAGMDefectDataset(overlap_val, project_root=root)
            with self.assertRaises(ValueError):
                validate_mobilenet_manifests(tr_ds, overlap_ds, train_csv, overlap_val)

            # Equivalent relative paths with distinct sample_ids are detected as leakage
            equiv_train_csv = root / "equiv_train.csv"
            equiv_val_csv = root / "equiv_val.csv"
            write_manifest_csv(
                [
                    {
                        "sample_id": "Class1_train_eq",
                        "dagm_class": "Class1",
                        "label": 1,
                        "class_name": "defective",
                        "image_path": "data/images/sample.png",
                        "mask_path": "data/masks/sample_label.png",
                        "source_split": "Train",
                    }
                ],
                equiv_train_csv,
            )
            write_manifest_csv(
                [
                    {
                        "sample_id": "Class1_val_eq",
                        "dagm_class": "Class1",
                        "label": 1,
                        "class_name": "defective",
                        "image_path": "./data/images/sample.png",
                        "mask_path": "",
                        "source_split": "Train",
                    }
                ],
                equiv_val_csv,
            )
            eq_tr_ds = DAGMDefectDataset(equiv_train_csv, project_root=root)
            eq_val_ds = DAGMDefectDataset(equiv_val_csv, project_root=root)
            with self.assertRaises(ValueError):
                validate_mobilenet_manifests(
                    eq_tr_ds, eq_val_ds, equiv_train_csv, equiv_val_csv
                )

            # Equivalent relative mask paths with distinct image paths are also rejected
            equiv_mask_val_csv = root / "equiv_mask_val.csv"
            write_manifest_csv(
                [
                    {
                        "sample_id": "Class1_val_mask_eq",
                        "dagm_class": "Class1",
                        "label": 1,
                        "class_name": "defective",
                        "image_path": "data/images/other_sample.png",
                        "mask_path": "./data/masks/sample_label.png",
                        "source_split": "Train",
                    }
                ],
                equiv_mask_val_csv,
            )
            eq_mask_val_ds = DAGMDefectDataset(equiv_mask_val_csv, project_root=root)
            with self.assertRaises(ValueError):
                validate_mobilenet_manifests(
                    eq_tr_ds, eq_mask_val_ds, equiv_train_csv, equiv_mask_val_csv
                )

    def test_worker_init_fn_seeds_python_numpy_and_torch(self) -> None:
        torch.manual_seed(12345)
        _seed_dataloader_worker(0)
        seq1 = (random.random(), float(np.random.rand()), float(torch.rand(1).item()))

        torch.manual_seed(12345)
        _seed_dataloader_worker(0)
        seq2 = (random.random(), float(np.random.rand()), float(torch.rand(1).item()))
        self.assertEqual(seq1, seq2)

        torch.manual_seed(54321)
        _seed_dataloader_worker(1)
        seq3 = (random.random(), float(np.random.rand()), float(torch.rand(1).item()))
        self.assertNotEqual(seq1, seq3)


class TestMobileNetV3TrainingAndExportCPU(unittest.TestCase):
    """Run tiny CPU end-to-end training and FP16 weights-only export verification."""

    def test_tiny_cpu_training_and_fp16_export_parity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_csv, val_csv, _ = _create_tiny_fixture(root)
            out_dir = root / "checkpoints" / "mobilenetv3_small"

            cfg = MobileNetV3TrainConfig(
                project_root=root,
                train_manifest=train_csv,
                val_manifest=val_csv,
                output_dir=out_dir,
                image_size=224,
                batch_size=3,
                grad_accum_steps=1,
                epochs=2,
                warmup_epochs=1,
                finetune_tail=True,
                unfreeze_from_block=9,
                patience=2,
                num_workers=0,
                use_amp=False,
                pretrained=False,
                seed=42,
                device="cpu",
            )
            summary = run_mobilenet_training(cfg)

            ckpt_path = out_dir / MOBILENET_CHECKPOINT_NAME
            history_path = out_dir / MOBILENET_HISTORY_NAME
            thresh_path = out_dir / MOBILENET_THRESHOLD_ANALYSIS_NAME
            config_path = out_dir / MOBILENET_CONFIG_NAME
            self.assertTrue(ckpt_path.is_file())
            self.assertTrue(history_path.is_file())
            self.assertTrue(thresh_path.is_file())
            self.assertTrue(config_path.is_file())
            self.assertEqual(len(summary["history"]), 2)
            self.assertIn("accuracy_constraint_satisfied", summary)
            self.assertIn("target_recall_met", summary)

            history_data = json.loads(history_path.read_text(encoding="utf-8"))
            self.assertEqual(history_data["architecture"], MOBILENET_ARCH)
            self.assertEqual(history_data["checkpoint_sha256"], summary["checkpoint_sha256"])
            self.assertIn("val_per_class_selected", history_data)

            # Preprocessing metadata must be present and consistent in checkpoint & experiment_config.json
            expected_preproc = {
                "input_size": [224, 224],
                "color_mode": "RGB",
                "interpolation": "BILINEAR",
                "normalization": {
                    "mean": [0.485, 0.456, 0.406],
                    "std": [0.229, 0.224, 0.225],
                },
            }
            saved_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            saved_config = json.loads(config_path.read_text(encoding="utf-8"))
            self.assertEqual(saved_ckpt["preprocessing"], expected_preproc)
            self.assertEqual(saved_config["preprocessing"], expected_preproc)

            # evaluate_mobilenet(split="val", manifest=.../test.csv) must be rejected
            test_csv = root / "test.csv"
            with self.assertRaises(ValueError):
                evaluate_mobilenet(
                    split="val",
                    checkpoint_path=ckpt_path,
                    manifest_path=test_csv,
                    output_json=out_dir / "blocked_val_eval.json",
                    project_root=root,
                    num_workers=0,
                    use_amp=False,
                    device_name="cpu",
                )

            # Legitimate split="test" evaluation succeeds on explicit request
            test_eval = evaluate_mobilenet(
                split="test",
                checkpoint_path=ckpt_path,
                manifest_path=test_csv,
                output_json=out_dir / "test_eval.json",
                project_root=root,
                num_workers=0,
                use_amp=False,
                device_name="cpu",
            )
            self.assertEqual(test_eval["split"], "test")
            self.assertEqual(test_eval["num_samples"], 4)

            # DataLoader with num_workers=1 + _seed_dataloader_worker works cleanly
            ds = DAGMDefectDataset(
                train_csv,
                project_root=root,
                transform=build_transforms(image_size=224, is_train=True),
            )
            gen1 = torch.Generator().manual_seed(42)
            gen2 = torch.Generator().manual_seed(42)
            batch1 = next(
                iter(
                    torch.utils.data.DataLoader(
                        ds,
                        batch_size=3,
                        shuffle=True,
                        num_workers=1,
                        generator=gen1,
                        worker_init_fn=_seed_dataloader_worker,
                    )
                )
            )[0]
            batch2 = next(
                iter(
                    torch.utils.data.DataLoader(
                        ds,
                        batch_size=3,
                        shuffle=True,
                        num_workers=1,
                        generator=gen2,
                        worker_init_fn=_seed_dataloader_worker,
                    )
                )
            )[0]
            self.assertTrue(torch.allclose(batch1, batch2))

            # Export to weights-only FP16 and verify <10 MB + strict load + parity
            fp16_weights = out_dir / "mobilenetv3_small_fp16_weights.pt"
            fp16_meta = out_dir / "mobilenetv3_small_fp16_metadata.json"
            meta = export_mobilenet_fp16(
                checkpoint_path=ckpt_path,
                export_weights_path=fp16_weights,
                metadata_json_path=fp16_meta,
                val_manifest=val_csv,
                project_root=root,
                parity_max_samples=4,
                device_name="cpu",
            )
            self.assertTrue(fp16_weights.is_file())
            self.assertTrue(fp16_meta.is_file())
            self.assertTrue(meta["artifact"]["below_10mb_portal_limit"])
            self.assertLess(meta["artifact"]["size_bytes"], 10_000_000)
            self.assertTrue(meta["parity_verification"]["strict_load_verified"])
            self.assertEqual(meta["parity_verification"]["fp32_compute_mode"], "cpu_fp32")
            self.assertEqual(
                meta["parity_verification"]["fp16_compute_mode"],
                "cpu_fp32_from_fp16_weights",
            )
            self.assertIn("mean_abs_logit_diff", meta["parity_verification"])
            self.assertTrue(meta["parity_verification"]["passed"])
            reloaded_export_sd = torch.load(fp16_weights, map_location="cpu", weights_only=True)
            self.assertEqual(reloaded_export_sd["classifier.3.weight"].dtype, torch.float16)
            self.assertEqual(meta["architecture"], MOBILENET_ARCH)
            self.assertEqual(meta["input_shape"], [1, 3, 224, 224])
            self.assertIn("production_readiness_disclaimer", meta)

            # Refuse exporting ResNet50 checkpoint
            resnet_ckpt = root / "checkpoints" / "week3_recall" / "best_week3_recall.pt"
            resnet_ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"model_state_dict": build_resnet50_classifier(pretrained=False).state_dict()},
                resnet_ckpt,
            )
            with self.assertRaises(ValueError):
                export_mobilenet_fp16(
                    checkpoint_path=resnet_ckpt,
                    export_weights_path=out_dir / "blocked.pt",
                    metadata_json_path=out_dir / "blocked.json",
                    val_manifest=val_csv,
                    project_root=root,
                )

    def test_selective_fp32_export_strict_mixed_load_and_dtype_preservation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_csv, val_csv, test_csv = _create_tiny_fixture(root)
            out_dir = root / "checkpoints" / "mobilenetv3_small"

            cfg = MobileNetV3TrainConfig(
                project_root=root,
                train_manifest=train_csv,
                val_manifest=val_csv,
                output_dir=out_dir,
                image_size=224,
                batch_size=3,
                grad_accum_steps=1,
                epochs=1,
                warmup_epochs=1,
                finetune_tail=False,
                num_workers=0,
                use_amp=False,
                pretrained=False,
                seed=42,
                device="cpu",
            )
            run_mobilenet_training(cfg)

            ckpt_path = out_dir / MOBILENET_CHECKPOINT_NAME
            sel_weights = out_dir / "mobilenetv3_small_selective_fp32_weights.pt"
            sel_meta = out_dir / "mobilenetv3_small_selective_fp32_metadata.json"

            # Reject test.csv in selective export
            with self.assertRaises(ValueError):
                export_mobilenet_selective_fp32(
                    checkpoint_path=ckpt_path,
                    export_weights_path=sel_weights,
                    metadata_json_path=sel_meta,
                    val_manifest=test_csv,
                    previous_fp16_metadata_path=None,
                    project_root=root,
                )

            meta = export_mobilenet_selective_fp32(
                checkpoint_path=ckpt_path,
                export_weights_path=sel_weights,
                metadata_json_path=sel_meta,
                val_manifest=val_csv,
                previous_fp16_metadata_path=None,
                project_root=root,
                smoke_test_samples=2,
                batch_size=2,
            )
            self.assertTrue(sel_weights.is_file())
            self.assertTrue(sel_meta.is_file())
            self.assertLess(meta["selective_fp32_export"]["size_bytes"], 10_000_000)
            self.assertTrue(meta["selective_fp32_export"]["below_10mb_portal_limit"])
            self.assertTrue(meta["selective_fp32_export"]["strict_mixed_dtype_load_verified"])
            self.assertIn("original_fp32_checkpoint", meta)
            self.assertIn("previous_all_fp16_export", meta)
            self.assertIn("selective_fp32_export", meta)
            self.assertEqual(meta["parity_smoke_test_subset"]["num_samples"], 2)
            self.assertEqual(meta["full_validation_parity_audit"]["num_samples"], 4)

            # Verify exact tensor dtypes on disk in serialized state_dict
            raw_sd = torch.load(sel_weights, map_location="cpu", weights_only=True)
            roles = classify_mobilenet_state_dict_roles(
                build_mobilenetv3_small_classifier(pretrained=False)
            )
            for key, tensor in raw_sd.items():
                if not tensor.is_floating_point():
                    continue
                if roles[key] in ("batchnorm", "depthwise_conv"):
                    self.assertEqual(tensor.dtype, torch.float32, msg=f"{key} ({roles[key]})")
                else:
                    self.assertEqual(tensor.dtype, torch.float16, msg=f"{key} ({roles[key]})")

            # Strict mixed-dtype load succeeds and preserves per-module dtypes after CPU inference
            loaded_model, inventory, _ = load_mobilenet_selective_checkpoint(sel_weights)
            self.assertEqual(inventory["batchnorm"]["floating_dtype"], "float32")
            self.assertEqual(inventory["depthwise_conv"]["floating_dtype"], "float32")
            self.assertEqual(inventory["pointwise_std_conv"]["floating_dtype"], "float16")
            self.assertEqual(inventory["squeeze_excitation"]["floating_dtype"], "float16")
            self.assertEqual(inventory["classifier"]["floating_dtype"], "float16")

            sample = torch.randn(2, 3, 224, 224)
            logits_cpu, mode_cpu = run_selective_inference(
                loaded_model, sample, device_name="cpu"
            )
            self.assertEqual(mode_cpu, "cpu_fp32_from_selective_weights")
            self.assertEqual(tuple(logits_cpu.shape), (2, 1))
            verify_selective_module_dtypes(loaded_model)

            if torch.cuda.is_available():
                logits_cuda, mode_cuda = run_selective_inference(
                    loaded_model, sample, device_name="cuda"
                )
                self.assertEqual(mode_cuda, "cuda_amp_selective_fp32")
                self.assertEqual(tuple(logits_cuda.shape), (2, 1))
                loaded_model.cpu()
                verify_selective_module_dtypes(loaded_model)

            # Reject wrong-dtype state_dicts (all-FP16 or all-FP32) in strict mixed loader
            all_fp16_path = out_dir / "wrong_all_fp16.pt"
            torch.save(
                {k: (v.half() if v.is_floating_point() else v) for k, v in raw_sd.items()},
                all_fp16_path,
            )
            with self.assertRaises(ValueError):
                load_mobilenet_selective_checkpoint(all_fp16_path)

            all_fp32_path = out_dir / "wrong_all_fp32.pt"
            torch.save(
                {k: (v.float() if v.is_floating_point() else v) for k, v in raw_sd.items()},
                all_fp32_path,
            )
            with self.assertRaises(ValueError):
                load_mobilenet_selective_checkpoint(all_fp32_path)

    def test_full_fp32_weights_only_export_strict_load_and_zero_diff(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_csv, val_csv, test_csv = _create_tiny_fixture(root)
            out_dir = root / "checkpoints" / "mobilenetv3_small"

            cfg = MobileNetV3TrainConfig(
                project_root=root,
                train_manifest=train_csv,
                val_manifest=val_csv,
                output_dir=out_dir,
                image_size=224,
                batch_size=3,
                grad_accum_steps=1,
                epochs=1,
                warmup_epochs=1,
                finetune_tail=False,
                num_workers=0,
                use_amp=False,
                pretrained=False,
                seed=42,
                device="cpu",
            )
            run_mobilenet_training(cfg)

            ckpt_path = out_dir / MOBILENET_CHECKPOINT_NAME
            fp32_weights = out_dir / "mobilenetv3_small_fp32_weights.pt"
            fp32_meta = out_dir / "mobilenetv3_small_fp32_metadata.json"

            # Reject test.csv, protected targets, best checkpoint overwrite via custom source, and identical out paths
            with self.assertRaises(ValueError):
                export_mobilenet_fp32(
                    checkpoint_path=ckpt_path,
                    export_weights_path=fp32_weights,
                    metadata_json_path=fp32_meta,
                    val_manifest=test_csv,
                    project_root=root,
                )
            with self.assertRaises(ValueError):
                export_mobilenet_fp32(
                    checkpoint_path=ckpt_path,
                    export_weights_path=out_dir / "mobilenetv3_small_selective_fp32_weights.pt",
                    metadata_json_path=fp32_meta,
                    val_manifest=val_csv,
                    project_root=root,
                )
            other_ckpt = out_dir / "custom_checkpoint.pt"
            other_ckpt.write_bytes(ckpt_path.read_bytes())
            with self.assertRaises(ValueError):
                export_mobilenet_fp32(
                    checkpoint_path=other_ckpt,
                    export_weights_path=out_dir / MOBILENET_CHECKPOINT_NAME,
                    metadata_json_path=fp32_meta,
                    val_manifest=val_csv,
                    project_root=root,
                )
            with self.assertRaises(ValueError):
                export_mobilenet_fp32(
                    checkpoint_path=ckpt_path,
                    export_weights_path=fp32_weights,
                    metadata_json_path=out_dir / "." / "mobilenetv3_small_fp32_weights.pt",
                    val_manifest=val_csv,
                    project_root=root,
                )

            meta = export_mobilenet_fp32(
                checkpoint_path=ckpt_path,
                export_weights_path=fp32_weights,
                metadata_json_path=fp32_meta,
                val_manifest=val_csv,
                project_root=root,
                batch_size=2,
            )
            self.assertTrue(fp32_weights.is_file())
            self.assertTrue(fp32_meta.is_file())
            self.assertTrue(meta["artifact"]["below_10mb_portal_limit"])
            self.assertLess(meta["artifact"]["size_bytes"], 10_000_000)
            self.assertTrue(meta["artifact"]["weights_only_state_dict_only"])
            self.assertTrue(meta["artifact"]["strict_load_verified"])
            self.assertTrue(meta["artifact"]["exact_state_dict_equal"])
            self.assertEqual(meta["artifact"]["max_state_dict_abs_diff"], 0.0)

            # Verify portable project-relative metadata paths and runnable example path
            self.assertEqual(
                meta["checkpoint_provenance"]["source_checkpoint"],
                "checkpoints/mobilenetv3_small/best_mobilenetv3_small.pt",
            )
            self.assertEqual(
                meta["checkpoint_provenance"]["train_manifest"],
                "train.csv",
            )
            self.assertEqual(
                meta["checkpoint_provenance"]["val_manifest"],
                "val.csv",
            )
            self.assertEqual(
                meta["artifact"]["weights_path"],
                "checkpoints/mobilenetv3_small/mobilenetv3_small_fp32_weights.pt",
            )
            self.assertEqual(
                meta["artifact"]["metadata_path"],
                "checkpoints/mobilenetv3_small/mobilenetv3_small_fp32_metadata.json",
            )
            self.assertEqual(
                meta["validation_split_provenance"]["manifest"],
                "val.csv",
            )
            for path_str in (
                meta["checkpoint_provenance"]["source_checkpoint"],
                meta["checkpoint_provenance"]["train_manifest"],
                meta["checkpoint_provenance"]["val_manifest"],
                meta["artifact"]["weights_path"],
                meta["artifact"]["metadata_path"],
                meta["validation_split_provenance"]["manifest"],
            ):
                self.assertFalse(Path(path_str).is_absolute())
                self.assertNotIn("/mnt/", path_str)

            # Verify metadata fields required for handoff provenance and runtime behavior
            self.assertEqual(meta["architecture"], MOBILENET_ARCH)
            self.assertEqual(meta["num_outputs"], 1)
            self.assertEqual(meta["output_activation"], "sigmoid")
            self.assertEqual(meta["preprocessing"]["color_mode"], "RGB")
            self.assertEqual(meta["preprocessing"]["interpolation"], "BILINEAR")
            self.assertEqual(meta["preprocessing"]["input_shape"], [1, 3, 224, 224])
            self.assertTrue(meta["validation_split_provenance"]["only_val_csv_used_for_parity"])
            self.assertFalse(meta["validation_split_provenance"]["test_csv_accessed"])
            self.assertFalse(meta["checkpoint_provenance"]["test_evaluation_performed"])
            snippet = meta["loading_and_inference_example"]["python_snippet"]
            self.assertIn(
                '"checkpoints/mobilenetv3_small/mobilenetv3_small_fp32_weights.pt"',
                snippet,
            )
            self.assertTrue(meta["parity_verification"]["exact_zero_diff_verified"])
            self.assertEqual(meta["parity_verification"]["cpu_fp32"]["max_abs_logit_diff"], 0.0)
            self.assertEqual(meta["parity_verification"]["cpu_fp32"]["max_abs_prob_diff"], 0.0)
            if torch.cuda.is_available():
                self.assertEqual(meta["parity_verification"]["cuda_amp"]["max_abs_prob_diff"], 0.0)
                self.assertEqual(
                    meta["parity_verification"]["cuda_fp32_no_amp"]["max_abs_prob_diff"], 0.0
                )

            # Verify on-disk weights-only payload contains ONLY state_dict with exact dtypes
            raw_sd = torch.load(fp32_weights, map_location="cpu", weights_only=True)
            self.assertIsInstance(raw_sd, dict)
            self.assertNotIn("model_state_dict", raw_sd)
            self.assertNotIn("optimizer_state_dict", raw_sd)
            src_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            src_sd = src_ckpt["model_state_dict"]
            self.assertEqual(set(raw_sd.keys()), set(src_sd.keys()))
            for key, tensor in raw_sd.items():
                if tensor.is_floating_point():
                    self.assertEqual(tensor.dtype, torch.float32)
                else:
                    self.assertEqual(tensor.dtype, src_sd[key].dtype)
                self.assertTrue(torch.equal(tensor.cpu(), src_sd[key].cpu()))

            # Strict reload into fresh instance and reject FP16 weights in strict FP32 loader
            reloaded_model, inv, _ = load_mobilenet_fp32_weights_only(fp32_weights)
            self.assertIn("float32", inv)
            reloaded_model.eval()
            with torch.inference_mode():
                x = torch.randn(2, 3, 224, 224)
                ref_model, _, _ = load_mobilenet_checkpoint(ckpt_path, map_location="cpu")
                ref_model.eval()
                self.assertTrue(torch.equal(ref_model(x), reloaded_model(x)))

            bad_fp16 = out_dir / "bad_fp16.pt"
            torch.save(
                {k: (v.half() if v.is_floating_point() else v) for k, v in raw_sd.items()},
                bad_fp16,
            )
            with self.assertRaises(ValueError):
                load_mobilenet_fp32_weights_only(bad_fp16)


if __name__ == "__main__":
    unittest.main()
