"""Unit and tiny-fixture tests for Week 3 recall-focused fine-tuning and evaluation."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.data.prepare_dataset import PROJECT_ROOT, write_manifest_csv
from src.models.resnet50 import (
    build_resnet50_classifier,
    compute_file_sha256,
    load_checkpoint_into_classifier,
)
from src.training.finetune import (
    DEFAULT_WEEK3_OUTPUT_DIR,
    WEEK3_CHECKPOINT_NAME,
    WEEK3_TEST_EVAL_NAME,
    Week3FinetuneConfig,
    _assert_safe_week3_output_dir,
    compare_pos_weight_multipliers,
    evaluate_week3_test,
    run_week3_finetune,
)
from src.training.metrics import (
    analyze_false_negatives,
    compute_binary_metrics,
    tune_threshold_recall_constrained,
)


def _create_tiny_multiclass_fixture(root: Path) -> tuple[Path, Path, Path]:
    """Create tiny synthetic Class1 + Class5 PNG manifests in a temp directory."""
    img_dir = root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    def make_rows(prefix: str, items: list[tuple[str, int]], source_split: str) -> list[dict]:
        rows = []
        for idx, (dagm_cls, label) in enumerate(items):
            fname = f"{prefix}_{dagm_cls}_{idx:02d}.png"
            arr = np.full((64, 64), 210 if label == 1 else 45, dtype=np.uint8)
            Image.fromarray(arr, mode="L").save(img_dir / fname)
            rows.append(
                {
                    "sample_id": f"{dagm_cls}_{prefix}_{idx:02d}",
                    "dagm_class": dagm_cls,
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


def _save_synthetic_week1_checkpoint(ckpt_path: Path, seed: int = 7) -> dict[str, torch.Tensor]:
    torch.manual_seed(seed)
    model = build_resnet50_classifier(pretrained=False, dropout=0.3)
    with torch.no_grad():
        model.fc[1].weight.fill_(0.1234)
        model.fc[1].bias.fill_(-0.5678)
    state_dict = {k: v.clone() for k, v in model.state_dict().items()}
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": 10,
            "stage": "finetune",
            "model_state_dict": state_dict,
            "best_val_loss": 0.0964,
            "best_threshold": 0.5,
            "pos_weight": 6.7311,
            "config": {"image_size": 224, "dropout": 0.3},
        },
        ckpt_path,
    )
    return state_dict


class TestCheckpointLoadingAndSeparation(unittest.TestCase):
    """Verify full binary-head restoration, compatibility errors, and dir separation."""

    def test_load_checkpoint_restores_trained_head_exact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "best_resnet50.pt"
            expected_sd = _save_synthetic_week1_checkpoint(ckpt_path)

            model, ckpt, sha = load_checkpoint_into_classifier(ckpt_path)
            self.assertEqual(sha, compute_file_sha256(ckpt_path))
            self.assertEqual(ckpt["epoch"], 10)
            self.assertTrue(torch.equal(model.fc[1].weight.detach(), expected_sd["fc.1.weight"]))
            self.assertTrue(torch.equal(model.fc[1].bias.detach(), expected_sd["fc.1.bias"]))

    def test_incompatible_checkpoint_fails_clearly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # Missing model_state_dict
            bad_dict_path = root / "bad_dict.pt"
            torch.save({"epoch": 1}, bad_dict_path)
            with self.assertRaises(ValueError):
                load_checkpoint_into_classifier(bad_dict_path)

            # Backbone-only state_dict (missing trained binary fc.1.*)
            backbone_only_path = root / "backbone_only.pt"
            backbone_sd = build_resnet50_classifier(pretrained=False).state_dict()
            backbone_sd.pop("fc.1.weight")
            torch.save({"model_state_dict": backbone_sd}, backbone_only_path)
            with self.assertRaises(ValueError):
                load_checkpoint_into_classifier(backbone_only_path)

            # Wrong classifier head shape (e.g. 6-class head instead of binary 1-logit head)
            wrong_head_path = root / "wrong_head.pt"
            wrong_sd = build_resnet50_classifier(pretrained=False).state_dict()
            wrong_sd["fc.1.weight"] = torch.zeros((6, 2048))
            wrong_sd["fc.1.bias"] = torch.zeros((6,))
            torch.save({"model_state_dict": wrong_sd}, wrong_head_path)
            with self.assertRaises(ValueError):
                load_checkpoint_into_classifier(wrong_head_path)

            # Missing backbone key -> strict RuntimeError
            missing_key_path = root / "missing_key.pt"
            missing_sd = build_resnet50_classifier(pretrained=False).state_dict()
            missing_sd.pop("conv1.weight")
            torch.save({"model_state_dict": missing_sd}, missing_key_path)
            with self.assertRaises(RuntimeError):
                load_checkpoint_into_classifier(missing_key_path)

    def test_week1_and_week3_directories_strictly_separated(self) -> None:
        self.assertEqual(DEFAULT_WEEK3_OUTPUT_DIR, PROJECT_ROOT / "checkpoints" / "week3_recall")
        with self.assertRaises(ValueError):
            _assert_safe_week3_output_dir(PROJECT_ROOT / "checkpoints")
        with self.assertRaises(ValueError):
            _assert_safe_week3_output_dir(PROJECT_ROOT / "checkpoints" / "dagm_1_6")
        with self.assertRaises(ValueError):
            _assert_safe_week3_output_dir(
                PROJECT_ROOT / "checkpoints" / "dagm_1_6" / "accidental_week3"
            )

        _assert_safe_week3_output_dir(PROJECT_ROOT / "checkpoints" / "week3_recall")
        _assert_safe_week3_output_dir(PROJECT_ROOT / "checkpoints" / "week3_sibling")
        _assert_safe_week3_output_dir(PROJECT_ROOT / "checkpoints" / "dagm_1_6_sibling")


class TestRecallThresholdSelectionAndAnalysis(unittest.TestCase):
    """Verify accuracy-constrained recall selection, tie-breaks, and Class5 errors."""

    def test_recall_constrained_selection_and_tie_breaking(self) -> None:
        # 25 samples: 20 negatives, 5 positives.
        # - For t in [0.10, 0.20]: TP=5, FN=0, FP=2, TN=18 -> Recall=1.00, Acc=23/25=0.92, Prec=5/7
        # - For t in [0.30, 0.40]: TP=5, FN=0, FP=1, TN=19 -> Recall=1.00, Acc=24/25=0.96, Prec=5/6
        # - For t >= 0.50: TP=4, FN=1, FP=0, TN=20 -> Recall=0.80, Acc=24/25=0.96, Prec=1.00
        # Among Acc >= 0.92, Recall=1.00 ties between t=0.10..0.40; tie-breaker must prefer higher precision (5/6).
        y_true = [0] * 20 + [1] * 5
        y_prob = [0.05] * 18 + [0.25, 0.45] + [0.45, 0.60, 0.70, 0.80, 0.90]
        #Wait: at t=0.20: 0.25>=0.20 -> FP=2, TP=5 -> Acc=0.92; at t=0.30..0.45: FP=1, TP=5 -> Acc=0.96, Prec=5/6!
        # Let's check t=0.50: 0.45<0.50 -> TP=4, FP=0 -> Recall=0.80.
        res = tune_threshold_recall_constrained(y_true, y_prob, min_accuracy=0.92)
        self.assertTrue(res["constraint_satisfied"])
        self.assertAlmostEqual(res["best_metrics"]["recall"], 1.0)
        self.assertAlmostEqual(res["best_metrics"]["precision"], 5 / 6)
        self.assertAlmostEqual(res["best_metrics"]["accuracy"], 24 / 25)
        self.assertGreaterEqual(res["best_threshold"], 0.26)
        self.assertLessEqual(res["best_threshold"], 0.45)
        self.assertEqual(res["best_metrics"]["confusion_matrix"], [[19, 1], [0, 5]])

    def test_accuracy_tie_break_when_recall_and_precision_tie(self) -> None:
        # 25 samples: 20 negatives, 5 positives.
        # Construct identical Recall (0.80) and Precision (4/5=0.80), impossible with fixed TP+FP unless TP differs:
        # TP=5, FP=0 -> P=1.0; TP=4, FP=1 -> P=4/5; wait: Precision=TP/(TP+FP) and Recall=TP/5,
        # so equal Recall AND equal Precision on the SAME y_true forces identical TP and FP -> identical TN and FN -> identical Accuracy!
        # Verify deterministic fallback to proximity to 0.50 when all metrics tie.
        y_true = [0] * 20 + [1] * 5
        y_prob = [0.10] * 19 + [0.40] + [0.60] * 5
        res = tune_threshold_recall_constrained(y_true, y_prob, min_accuracy=0.92)
        self.assertTrue(res["constraint_satisfied"])
        self.assertAlmostEqual(res["best_threshold"], 0.50)

    def test_accuracy_constraint_not_satisfied_explicitly_recorded(self) -> None:
        # 10 samples where max achievable accuracy at any threshold is 0.60 (< 0.92).
        y_true = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
        y_prob = [0.9, 0.8, 0.7, 0.6, 0.2, 0.1, 0.2, 0.3, 0.4, 0.85]
        res = tune_threshold_recall_constrained(y_true, y_prob, min_accuracy=0.92)
        self.assertFalse(res["constraint_satisfied"])
        self.assertEqual(res["eligible_count"], 0)
        self.assertLess(res["best_metrics"]["accuracy"], 0.92)

    def test_confusion_matrix_metrics_and_class5_fn_analysis(self) -> None:
        records = [
            {"sample_id": "Class1_1", "dagm_class": "Class1", "image_path": "c1_pos.png"},
            {"sample_id": "Class5_1", "dagm_class": "Class5", "image_path": "c5_fn_both.png"},
            {"sample_id": "Class5_2", "dagm_class": "Class5", "image_path": "c5_rescued.png"},
            {"sample_id": "Class5_3", "dagm_class": "Class5", "image_path": "c5_neg.png"},
        ]
        y_true = [1, 1, 1, 0]
        y_prob = [0.90, 0.20, 0.40, 0.10]

        metrics = compute_binary_metrics(y_true, y_prob, threshold=0.35)
        self.assertEqual(metrics["confusion_matrix"], [[1, 0], [1, 2]])
        self.assertEqual((metrics["tn"], metrics["fp"], metrics["fn"], metrics["tp"]), (1, 0, 1, 2))
        self.assertAlmostEqual(metrics["recall"], 2 / 3)
        self.assertAlmostEqual(metrics["fnr"], 1 / 3)

        c5 = analyze_false_negatives(
            records=records,
            y_true=y_true,
            y_prob=y_prob,
            selected_threshold=0.35,
            default_threshold=0.50,
            dagm_class_filter="Class5",
        )
        self.assertEqual(c5["positive_samples"], 2)
        self.assertEqual(c5["fn_count_at_0_50"], 2)
        self.assertEqual(c5["fn_count_at_selected_threshold"], 1)
        self.assertEqual(len(c5["error_cases_union"]), 2)
        self.assertEqual(c5["false_negatives_at_selected_threshold"][0]["image_path"], "c5_fn_both.png")
        self.assertAlmostEqual(
            c5["false_negatives_at_selected_threshold"][0]["predicted_probability"], 0.20
        )
        rescued = next(x for x in c5["error_cases_union"] if x["image_path"] == "c5_rescued.png")
        self.assertEqual(rescued["pred_at_0_50"], 0)
        self.assertEqual(rescued["pred_at_selected_threshold"], 1)


class TestWeek3WorkflowEndToEndCPU(unittest.TestCase):
    """Tiny CPU smoke tests for test-split isolation, multiplier config, and eval."""

    def test_rejects_test_manifest_in_training_or_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_csv, _, test_csv = _create_tiny_multiclass_fixture(root)
            source_ckpt = root / "w1" / "best_resnet50.pt"
            _save_synthetic_week1_checkpoint(source_ckpt)

            cfg = Week3FinetuneConfig(
                project_root=root,
                source_checkpoint=source_ckpt,
                train_manifest=train_csv,
                val_manifest=test_csv,
                output_dir=root / "week3_out",
                epochs=1,
                num_workers=0,
                use_amp=False,
                device="cpu",
            )
            with self.assertRaises(ValueError):
                run_week3_finetune(cfg)

    def test_finetune_multiplier_and_final_evaluation_uses_val_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_csv, val_csv, test_csv = _create_tiny_multiclass_fixture(root)
            source_ckpt = root / "w1" / "best_resnet50.pt"
            _save_synthetic_week1_checkpoint(source_ckpt)
            w1_test_json = root / "w1" / "test_evaluation.json"
            w1_test_json.write_text(
                json.dumps(
                    {
                        "metrics_at_threshold": {
                            "accuracy": 0.90,
                            "precision": 0.90,
                            "recall": 0.90,
                            "f1": 0.90,
                            "f2": 0.90,
                            "fnr": 0.10,
                        }
                    }
                ),
                encoding="utf-8",
            )

            out_dir = root / "checkpoints" / "week3_recall"
            base_cfg = Week3FinetuneConfig(
                project_root=root,
                source_checkpoint=source_ckpt,
                week1_history_path=None,
                train_manifest=train_csv,
                val_manifest=val_csv,
                output_dir=out_dir,
                image_size=224,
                batch_size=4,
                grad_accum_steps=1,
                epochs=1,
                patience=2,
                pos_weight_multiplier=1.0,
                min_val_accuracy=0.50,
                seed=42,
                num_workers=0,
                use_amp=False,
                device="cpu",
            )
            comp = compare_pos_weight_multipliers((1.0, 1.5), base_cfg)
            self.assertEqual(len(comp["candidates"]), 2)
            self.assertAlmostEqual(comp["candidates"][0]["effective_pos_weight"], 2.0)
            self.assertAlmostEqual(comp["candidates"][1]["effective_pos_weight"], 3.0)

            best_ckpt_path = out_dir / WEEK3_CHECKPOINT_NAME
            self.assertTrue(best_ckpt_path.is_file())
            self.assertTrue((out_dir / "week3_training_history.json").is_file())
            self.assertTrue((out_dir / "week3_validation_threshold_analysis.json").is_file())
            self.assertTrue((out_dir / "week3_experiment_config.json").is_file())

            ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
            val_selected_threshold = float(ckpt["best_threshold"])

            test_report = evaluate_week3_test(
                checkpoint_path=best_ckpt_path,
                test_manifest=test_csv,
                week1_test_eval_path=w1_test_json,
                output_json=out_dir / WEEK3_TEST_EVAL_NAME,
                project_root=root,
                batch_size=4,
                num_workers=0,
                use_amp=False,
                device_name="cpu",
            )
            self.assertEqual(test_report["threshold_used"], val_selected_threshold)
            self.assertEqual(sorted(test_report["per_class_at_selected_threshold"].keys()), ["Class1", "Class5"])
            self.assertIn("week1_test_comparison", test_report)
            self.assertIn("DAGM 2007", test_report["benchmark_disclaimer"])


if __name__ == "__main__":
    unittest.main()
