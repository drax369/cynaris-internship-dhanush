"""Tests for conservative train-only augmentations, determinism, and mask alignment."""

from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from src.data.dataset import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    DAGMDefectDataset,
    DefectTransform,
    build_transforms,
)
from src.data.prepare_dataset import write_manifest_csv


def _unnormalize(tensor: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, dtype=tensor.dtype).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=tensor.dtype).view(3, 1, 1)
    return tensor * std + mean


class TestAugmentationsAndAlignment(unittest.TestCase):
    """Verify deterministic eval transforms, train augmentations, and mask alignment."""

    def test_eval_transform_is_deterministic_and_unchanged(self) -> None:
        arr = np.random.default_rng(123).integers(0, 256, size=(512, 512), dtype=np.uint8)
        pil_img = Image.fromarray(arr, mode="L").convert("RGB")
        mask_arr = np.zeros((512, 512), dtype=np.uint8)
        mask_arr[32:96, 48:112] = 255
        pil_mask = Image.fromarray(mask_arr, mode="L")

        eval_transform = build_transforms(image_size=224, is_train=False)
        reference_compose = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

        out_a, mask_a = eval_transform(pil_img, pil_mask)
        out_b, mask_b = eval_transform(pil_img, pil_mask)
        ref_out = reference_compose(pil_img)

        self.assertTrue(torch.equal(out_a, out_b))
        self.assertTrue(torch.equal(mask_a, mask_b))
        self.assertTrue(torch.equal(out_a, ref_out))
        self.assertTrue(torch.equal(eval_transform(pil_img), ref_out))

    def test_train_transform_stochastic_and_backward_compatible(self) -> None:
        arr = np.full((256, 256), 120, dtype=np.uint8)
        arr[20:80, 30:70] = 240
        pil_rgb = Image.fromarray(arr, mode="L").convert("RGB")
        pil_gray = Image.fromarray(arr, mode="L")

        train_transform = build_transforms(image_size=224, is_train=True)
        self.assertIsInstance(train_transform, DefectTransform)

        random.seed(42)
        draws = [train_transform(pil_rgb) for _ in range(12)]
        for t in draws:
            self.assertEqual(tuple(t.shape), (3, 224, 224))
            self.assertTrue(torch.isfinite(t).all())

        # Confirm stochastic variation across draws.
        unique_tensors = {tuple(t.flatten()[:16].tolist()) for t in draws}
        self.assertGreater(len(unique_tensors), 1)

        # Confirm grayscale (convert_rgb=False) single-channel works with brightness/contrast jitter.
        gray_transform = build_transforms(
            image_size=224, is_train=True, mean=(0.5,), std=(0.5,)
        )
        gray_out = gray_transform(pil_gray)
        self.assertEqual(tuple(gray_out.shape), (1, 224, 224))

    def test_joint_image_mask_spatial_alignment_across_flips_and_rotations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir = root / "images"
            mask_dir = root / "masks"
            img_dir.mkdir()
            mask_dir.mkdir()

            # Asymmetric L-shaped defect in top-left quadrant of a 512x512 dark image.
            img_arr = np.full((512, 512), 20, dtype=np.uint8)
            mask_arr = np.zeros((512, 512), dtype=np.uint8)
            img_arr[40:160, 50:90] = 240
            img_arr[120:160, 50:150] = 240
            mask_arr[40:160, 50:90] = 255
            mask_arr[120:160, 50:150] = 255

            Image.fromarray(img_arr, mode="L").save(img_dir / "def.png")
            Image.fromarray(mask_arr, mode="L").save(mask_dir / "def_mask.png")
            Image.fromarray(np.full((512, 512), 80, dtype=np.uint8), mode="L").save(
                img_dir / "clean.png"
            )

            manifest = root / "train.csv"
            write_manifest_csv(
                [
                    {
                        "sample_id": "0001",
                        "label": 1,
                        "class_name": "defective",
                        "image_path": "images/def.png",
                        "mask_path": "masks/def_mask.png",
                        "source_split": "Train",
                    },
                    {
                        "sample_id": "0002",
                        "label": 0,
                        "class_name": "non_defective",
                        "image_path": "images/clean.png",
                        "mask_path": "",
                        "source_split": "Train",
                    },
                ],
                manifest,
            )

            dataset = DAGMDefectDataset(
                manifest_path=manifest,
                project_root=root,
                transform=build_transforms(image_size=224, is_train=True),
                return_mask=True,
                mask_size=(224, 224),
            )

            random.seed(42)
            centroids: set[tuple[int, int]] = set()
            for _ in range(32):
                img_t, label, mask_t = dataset[0]
                self.assertEqual(label, 1)
                self.assertEqual(tuple(img_t.shape), (3, 224, 224))
                self.assertEqual(tuple(mask_t.shape), (1, 224, 224))

                # NEAREST interpolation must preserve strictly binary mask values {0, 1}.
                unique_vals = set(torch.unique(mask_t).tolist())
                self.assertTrue(unique_vals.issubset({0.0, 1.0}))
                self.assertGreater(float(mask_t.sum()), 0.0)

                unnorm = _unnormalize(img_t)[0]
                fg_mask = mask_t[0] > 0.5
                bg_mask = ~fg_mask

                # Defect marker pixels must align strictly with transformed mask pixels.
                fg_mean = float(unnorm[fg_mask].mean())
                bg_mean = float(unnorm[bg_mask].mean())
                self.assertGreater(fg_mean - bg_mean, 0.55)

                ys, xs = torch.where(fg_mask)
                centroids.add((int(ys.float().mean().round()), int(xs.float().mean().round())))

            # Across 32 draws of flips + 90-deg rotations, multiple distinct quadrants appear.
            self.assertGreaterEqual(len(centroids), 4)

            # Non-defective image keeps all-zero mask under train transforms.
            clean_img, clean_label, clean_mask = dataset[1]
            self.assertEqual(clean_label, 0)
            self.assertEqual(tuple(clean_img.shape), (3, 224, 224))
            self.assertEqual(float(clean_mask.sum()), 0.0)

            # Custom single-argument Compose transform remains compatible with return_mask=True.
            custom_ds = DAGMDefectDataset(
                manifest_path=manifest,
                project_root=root,
                transform=transforms.Compose(
                    [transforms.Resize((224, 224)), transforms.ToTensor()]
                ),
                return_mask=True,
                mask_size=(224, 224),
            )
            c_img, c_lbl, c_mask = custom_ds[0]
            self.assertEqual(c_lbl, 1)
            self.assertEqual(tuple(c_img.shape), (3, 224, 224))
            self.assertEqual(tuple(c_mask.shape), (1, 224, 224))
            self.assertGreater(float(c_mask.sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
