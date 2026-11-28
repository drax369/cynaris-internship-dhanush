"""Extract, parse, split, and validate the DAGM 2007 Class 1 dataset."""

from __future__ import annotations

import argparse
import csv
import random
import shutil
import zipfile
from collections import Counter
from pathlib import Path
from typing import Iterable

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ZIP_PATH = PROJECT_ROOT / "data" / "raw" / "Class1.zip"
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

LABEL_NAMES = {
    0: "non_defective",
    1: "defective",
}

MANIFEST_FIELDNAMES = [
    "sample_id",
    "label",
    "class_name",
    "image_path",
    "mask_path",
    "source_split",
]


def extract_archive(
    zip_path: Path = DEFAULT_ZIP_PATH,
    raw_dir: Path = DEFAULT_RAW_DIR,
    overwrite: bool = False,
) -> dict[str, int]:
    """Extract Class1.zip into ``raw_dir`` while ignoring Windows Thumbs.db files.

    The source archive is opened read-only and never modified or removed.
    """
    zip_path = Path(zip_path)
    raw_dir = Path(raw_dir)
    if not zip_path.is_file():
        raise FileNotFoundError(f"Dataset archive not found: {zip_path}")

    raw_dir_resolved = raw_dir.resolve()
    extracted_files = 0
    skipped_thumbs = 0
    skipped_existing = 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            entry_name = info.filename
            if not entry_name or info.is_dir():
                continue

            entry_parts = Path(entry_name).parts
            if any(part.lower() == "thumbs.db" for part in entry_parts):
                skipped_thumbs += 1
                continue

            target_path = (raw_dir / entry_name).resolve()
            if not target_path.is_relative_to(raw_dir_resolved):
                raise ValueError(f"Unsafe zip entry path detected: {entry_name}")

            target_path.parent.mkdir(parents=True, exist_ok=True)
            if target_path.exists() and not overwrite:
                skipped_existing += 1
                continue

            with zf.open(info, "r") as src_file, open(target_path, "wb") as dst_file:
                shutil.copyfileobj(src_file, dst_file)
            extracted_files += 1

    return {
        "extracted_files": extracted_files,
        "skipped_existing": skipped_existing,
        "skipped_thumbs": skipped_thumbs,
    }


def parse_labels_file(
    labels_path: Path,
    split_dir: Path,
    source_split: str,
    project_root: Path = PROJECT_ROOT,
) -> list[dict[str, str | int]]:
    """Parse a DAGM 2007 ``Labels.txt`` file and verify referenced images/masks."""
    labels_path = Path(labels_path)
    split_dir = Path(split_dir)
    project_root = Path(project_root)

    if not labels_path.is_file():
        raise FileNotFoundError(f"Labels file not found: {labels_path}")

    lines = [
        line.rstrip("\r\n")
        for line in labels_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not lines:
        raise ValueError(f"Labels file is empty: {labels_path}")

    header = lines[0].strip()
    if header != "1":
        raise ValueError(f"Unexpected header '{header}' in {labels_path}; expected '1'")

    records: list[dict[str, str | int]] = []
    for line_no, raw_line in enumerate(lines[1:], start=2):
        parts = [part for part in raw_line.split("\t") if part != ""]
        if len(parts) < 5:
            raise ValueError(
                f"Malformed row at line {line_no} in {labels_path}: {raw_line!r}"
            )

        sample_id = parts[0].strip()
        label = int(parts[1].strip())
        if label not in LABEL_NAMES:
            raise ValueError(f"Unexpected label {label!r} at line {line_no} in {labels_path}")

        image_rel_name = parts[2].strip()
        mask_rel_name = parts[4].strip()

        image_abs = split_dir / image_rel_name
        if not image_abs.is_file():
            raise FileNotFoundError(f"Missing image referenced in {labels_path}: {image_abs}")

        if label == 1:
            if mask_rel_name in {"", "0"}:
                raise ValueError(
                    f"Defective sample {sample_id} in {labels_path} has no mask filename"
                )
            mask_abs = split_dir / "Label" / mask_rel_name
            if not mask_abs.is_file():
                raise FileNotFoundError(f"Missing mask referenced in {labels_path}: {mask_abs}")
            mask_rel = mask_abs.relative_to(project_root).as_posix()
        else:
            if mask_rel_name not in {"", "0"}:
                raise ValueError(
                    f"Non-defective sample {sample_id} unexpectedly lists mask {mask_rel_name!r}"
                )
            mask_rel = ""

        records.append(
            {
                "sample_id": sample_id,
                "label": label,
                "class_name": LABEL_NAMES[label],
                "image_path": image_abs.relative_to(project_root).as_posix(),
                "mask_path": mask_rel,
                "source_split": source_split,
            }
        )

    return records


def stratified_train_val_split(
    records: Iterable[dict[str, str | int]],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[dict[str, str | int]], list[dict[str, str | int]]]:
    """Deterministically split training records into stratified train/val subsets."""
    if not 0.0 < val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")

    by_label: dict[int, list[dict[str, str | int]]] = {0: [], 1: []}
    for record in records:
        label = int(record["label"])
        if label not in by_label:
            raise ValueError(f"Unsupported label {label!r}")
        by_label[label].append(dict(record))

    rng = random.Random(seed)
    train_records: list[dict[str, str | int]] = []
    val_records: list[dict[str, str | int]] = []

    for label in sorted(by_label):
        group = sorted(by_label[label], key=lambda item: str(item["sample_id"]))
        if len(group) < 2:
            raise ValueError(f"Need at least 2 samples for label {label} to stratify")

        rng.shuffle(group)
        val_count = max(1, min(len(group) - 1, round(len(group) * val_ratio)))
        val_records.extend(group[:val_count])
        train_records.extend(group[val_count:])

    train_records.sort(key=lambda item: str(item["sample_id"]))
    val_records.sort(key=lambda item: str(item["sample_id"]))
    return train_records, val_records


def write_manifest_csv(records: Iterable[dict[str, str | int]], output_path: Path) -> None:
    """Write dataset manifest rows to a UTF-8 CSV file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDNAMES)
        writer.writeheader()
        for record in records:
            writer.writerow({field: record[field] for field in MANIFEST_FIELDNAMES})


def read_manifest_csv(csv_path: Path) -> list[dict[str, str | int]]:
    """Read a manifest CSV file back into typed records."""
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Manifest CSV not found: {csv_path}")

    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != MANIFEST_FIELDNAMES:
            raise ValueError(
                f"Unexpected CSV columns in {csv_path}: {reader.fieldnames}"
            )
        rows: list[dict[str, str | int]] = []
        for row in reader:
            row["label"] = int(row["label"])
            rows.append(row)
        return rows


def validate_prepared_dataset(
    project_root: Path = PROJECT_ROOT,
    raw_class_dir: Path | None = None,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
) -> dict[str, object]:
    """Validate extracted files, CSV manifests, dimensions, class balance, and split isolation."""
    project_root = Path(project_root)
    processed_dir = Path(processed_dir)
    if raw_class_dir is None:
        raw_class_dir = project_root / "data" / "raw" / "Class1"

    thumbs_files = [
        p for p in raw_class_dir.rglob("*") if p.is_file() and p.name.lower() == "thumbs.db"
    ]
    if thumbs_files:
        raise AssertionError(f"Unexpected Thumbs.db files found: {thumbs_files}")

    train_rows = read_manifest_csv(processed_dir / "train.csv")
    val_rows = read_manifest_csv(processed_dir / "val.csv")
    test_rows = read_manifest_csv(processed_dir / "test.csv")

    split_map = {"train": train_rows, "val": val_rows, "test": test_rows}

    # Verify zero overlap across splits by sample_id and image_path.
    seen_ids: dict[str, set[str]] = {}
    seen_paths: dict[str, set[str]] = {}
    for split_name, rows in split_map.items():
        ids = [str(r["sample_id"]) for r in rows]
        paths = [str(r["image_path"]) for r in rows]
        if len(ids) != len(set(ids)):
            raise AssertionError(f"Duplicate sample_id found within {split_name}")
        if len(paths) != len(set(paths)):
            raise AssertionError(f"Duplicate image_path found within {split_name}")
        seen_ids[split_name] = set(ids)
        seen_paths[split_name] = set(paths)

    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        id_overlap = seen_ids[left] & seen_ids[right]
        path_overlap = seen_paths[left] & seen_paths[right]
        if id_overlap or path_overlap:
            raise AssertionError(
                f"Split leakage between {left} and {right}: "
                f"ids={len(id_overlap)}, paths={len(path_overlap)}"
            )

    # Verify source split purity: train/val only from Train, test only from Test.
    for split_name in ("train", "val"):
        sources = {str(r["source_split"]) for r in split_map[split_name]}
        if sources != {"Train"}:
            raise AssertionError(f"{split_name}.csv contains non-Train records: {sources}")

    test_sources = {str(r["source_split"]) for r in test_rows}
    if test_sources != {"Test"}:
        raise AssertionError(f"test.csv contains non-Test records: {test_sources}")

    image_sizes: set[tuple[int, int]] = set()
    image_modes: set[str] = set()
    mask_sizes: set[tuple[int, int]] = set()
    summary_splits: dict[str, dict[str, object]] = {}

    for split_name, rows in split_map.items():
        counts = Counter(int(r["label"]) for r in rows)
        mask_count = 0
        for row in rows:
            label = int(row["label"])
            if label not in LABEL_NAMES or row["class_name"] != LABEL_NAMES[label]:
                raise AssertionError(f"Invalid label/class_name in {split_name}: {row}")

            img_abs = project_root / str(row["image_path"])
            if not img_abs.is_file():
                raise FileNotFoundError(f"Missing image in {split_name}: {img_abs}")
            with Image.open(img_abs) as img:
                img.verify()
            with Image.open(img_abs) as img:
                img_size = img.size
                image_sizes.add(img_size)
                image_modes.add(img.mode)

            mask_rel = str(row["mask_path"])
            if label == 1:
                if not mask_rel:
                    raise AssertionError(f"Missing mask_path for defective row: {row}")
                mask_abs = project_root / mask_rel
                if not mask_abs.is_file():
                    raise FileNotFoundError(f"Missing mask in {split_name}: {mask_abs}")
                with Image.open(mask_abs) as mask_img:
                    mask_img.verify()
                with Image.open(mask_abs) as mask_img:
                    mask_sizes.add(mask_img.size)
                    if mask_img.size != img_size:
                        raise AssertionError(
                            f"Mask size {mask_img.size} != image size {img_size} for {row}"
                        )
                mask_count += 1
            elif mask_rel != "":
                raise AssertionError(f"Unexpected mask_path for non-defective row: {row}")

        summary_splits[split_name] = {
            "total": len(rows),
            "non_defective": counts[0],
            "defective": counts[1],
            "masks": mask_count,
        }

    return {
        "splits": summary_splits,
        "image_sizes": sorted(image_sizes),
        "image_modes": sorted(image_modes),
        "mask_sizes": sorted(mask_sizes),
    }


def prepare_dataset(
    project_root: Path = PROJECT_ROOT,
    zip_path: Path = DEFAULT_ZIP_PATH,
    raw_dir: Path = DEFAULT_RAW_DIR,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    val_ratio: float = 0.2,
    seed: int = 42,
    overwrite_extract: bool = False,
) -> dict[str, object]:
    """Run extraction, label parsing, stratified 80/20 split, CSV export, and validation."""
    extraction_stats = extract_archive(
        zip_path=zip_path,
        raw_dir=raw_dir,
        overwrite=overwrite_extract,
    )

    class_dir = raw_dir / "Class1"
    train_records = parse_labels_file(
        labels_path=class_dir / "Train" / "Label" / "Labels.txt",
        split_dir=class_dir / "Train",
        source_split="Train",
        project_root=project_root,
    )
    test_records = parse_labels_file(
        labels_path=class_dir / "Test" / "Label" / "Labels.txt",
        split_dir=class_dir / "Test",
        source_split="Test",
        project_root=project_root,
    )

    train_split, val_split = stratified_train_val_split(
        train_records, val_ratio=val_ratio, seed=seed
    )

    write_manifest_csv(train_split, processed_dir / "train.csv")
    write_manifest_csv(val_split, processed_dir / "val.csv")
    write_manifest_csv(test_records, processed_dir / "test.csv")

    validation_summary = validate_prepared_dataset(
        project_root=project_root,
        raw_class_dir=class_dir,
        processed_dir=processed_dir,
    )
    return {
        "extraction": extraction_stats,
        "validation": validation_summary,
        "seed": seed,
        "val_ratio": val_ratio,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract, split, and validate DAGM 2007 Class 1 manifests."
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for split.")
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.2,
        help="Validation fraction drawn from official Train split.",
    )
    parser.add_argument(
        "--overwrite-extract",
        action="store_true",
        help="Overwrite already extracted files in data/raw/Class1/.",
    )
    args = parser.parse_args()

    result = prepare_dataset(
        val_ratio=args.val_ratio,
        seed=args.seed,
        overwrite_extract=args.overwrite_extract,
    )
    ext = result["extraction"]
    val = result["validation"]
    print(
        f"Extraction: extracted={ext['extracted_files']}, "
        f"skipped_existing={ext['skipped_existing']}, "
        f"ignored_thumbs={ext['skipped_thumbs']}"
    )
    for split_name, stats in val["splits"].items():
        print(
            f"{split_name}.csv: total={stats['total']}, "
            f"non_defective={stats['non_defective']}, "
            f"defective={stats['defective']}, masks={stats['masks']}"
        )
    print(f"Image sizes: {val['image_sizes']}, modes: {val['image_modes']}")


if __name__ == "__main__":
    main()
