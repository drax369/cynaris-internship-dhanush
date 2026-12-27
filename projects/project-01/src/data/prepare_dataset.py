"""Extract, parse, split, and validate DAGM 2007 Class 1 and Classes 1-6 datasets."""

from __future__ import annotations

import argparse
import csv
import random
import re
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
DEFAULT_MULTICLASS_PROCESSED_DIR = DEFAULT_PROCESSED_DIR / "dagm_1_6"

ALLOWED_DAGM_CLASSES = (1, 2, 3, 4, 5, 6)
_CLASS_DIR_PATTERN = re.compile(r"Class([1-9]\d*)")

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

MULTICLASS_MANIFEST_FIELDNAMES = [
    "sample_id",
    "dagm_class",
    "label",
    "class_name",
    "image_path",
    "mask_path",
    "source_split",
]


def validate_dagm_classes(classes: Iterable[int]) -> tuple[int, ...]:
    """Validate requested DAGM class IDs, strictly restricting to development Classes 1-6."""
    normalized: list[int] = []
    seen: set[int] = set()
    for raw_id in classes:
        class_id = int(raw_id)
        if class_id not in ALLOWED_DAGM_CLASSES:
            raise ValueError(
                f"Unsupported DAGM class {class_id}; only development Classes 1-6 "
                "are permitted (competition Classes 7-10 are excluded)."
            )
        if class_id not in seen:
            seen.add(class_id)
            normalized.append(class_id)
    if not normalized:
        raise ValueError("At least one DAGM class in 1-6 must be specified.")
    return tuple(normalized)


def _infer_dagm_class_from_path(image_path: str) -> str:
    for part in Path(image_path).parts:
        match = _CLASS_DIR_PATTERN.fullmatch(part)
        if match:
            return part
    return ""


def _normalize_class_zip_member(entry_name: str, class_id: int) -> Path | None:
    """Normalize archive paths across wrapped (ClassK/Train/...) and flat (Train/...) layouts."""
    rel = Path(entry_name.replace("\\", "/"))
    parts = [part for part in rel.parts if part not in ("", ".")]
    if not parts:
        return None
    if any(part.lower() in {"thumbs.db", "__macosx", ".ds_store"} for part in parts):
        return None

    first_lower = parts[0].lower()
    expected_prefix = f"class{class_id}"
    if first_lower == expected_prefix:
        sub_parts = parts[1:]
    elif first_lower in {"train", "test"}:
        sub_parts = parts
    elif first_lower.startswith("class"):
        return None
    else:
        return None

    if not sub_parts or sub_parts[0].lower() not in {"train", "test"}:
        return None
    return Path(*sub_parts)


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


def extract_class_archive(
    zip_path: Path,
    raw_dir: Path = DEFAULT_RAW_DIR,
    class_id: int = 1,
    overwrite: bool = False,
) -> dict[str, int]:
    """Extract and normalize a DAGM Class archive into ``raw_dir/Class{class_id}/``."""
    validate_dagm_classes([class_id])
    zip_path = Path(zip_path)
    raw_dir = Path(raw_dir)
    if not zip_path.is_file():
        raise FileNotFoundError(f"Dataset archive not found for Class{class_id}: {zip_path}")

    class_root = (raw_dir / f"Class{class_id}").resolve()
    class_root.mkdir(parents=True, exist_ok=True)

    extracted_files = 0
    skipped_thumbs = 0
    skipped_existing = 0
    skipped_other = 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            entry_name = info.filename
            if not entry_name or info.is_dir():
                continue

            parts = Path(entry_name.replace("\\", "/")).parts
            if any(part.lower() == "thumbs.db" for part in parts):
                skipped_thumbs += 1
                continue

            rel_member = _normalize_class_zip_member(entry_name, class_id=class_id)
            if rel_member is None:
                skipped_other += 1
                continue

            target_path = (class_root / rel_member).resolve()
            if not target_path.is_relative_to(class_root):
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
        "skipped_other": skipped_other,
    }


def _validate_labels_header(header: str, labels_path: Path, dagm_class: str | None) -> None:
    stripped = header.strip()
    if dagm_class is None:
        if stripped not in {str(c) for c in ALLOWED_DAGM_CLASSES}:
            raise ValueError(
                f"Unexpected header {stripped!r} in {labels_path}; expected class ID in 1-6"
            )
        return

    match = _CLASS_DIR_PATTERN.fullmatch(dagm_class)
    if not match:
        raise ValueError(f"Invalid dagm_class {dagm_class!r}")
    class_id = int(match.group(1))
    validate_dagm_classes([class_id])

    allowed_headers = {"1", str(class_id)}
    if stripped not in allowed_headers:
        raise ValueError(
            f"Unexpected header {stripped!r} in {labels_path} for {dagm_class}; "
            f"expected one of {sorted(allowed_headers)}"
        )


def parse_labels_file(
    labels_path: Path,
    split_dir: Path,
    source_split: str,
    project_root: Path = PROJECT_ROOT,
    dagm_class: str | None = None,
    namespace_sample_id: bool = False,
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

    _validate_labels_header(lines[0], labels_path=labels_path, dagm_class=dagm_class)

    resolved_class = dagm_class or _infer_dagm_class_from_path(
        split_dir.relative_to(project_root).as_posix()
        if split_dir.is_relative_to(project_root)
        else str(split_dir)
    )

    records: list[dict[str, str | int]] = []
    for line_no, raw_line in enumerate(lines[1:], start=2):
        parts = raw_line.split()
        if len(parts) < 5:
            raise ValueError(
                f"Malformed row at line {line_no} in {labels_path}: {raw_line!r}"
            )

        raw_id = parts[0].strip()
        sample_id = f"{dagm_class}_{raw_id}" if (namespace_sample_id and dagm_class) else raw_id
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

        record: dict[str, str | int] = {
            "sample_id": sample_id,
            "label": label,
            "class_name": LABEL_NAMES[label],
            "image_path": image_abs.relative_to(project_root).as_posix(),
            "mask_path": mask_rel,
            "source_split": source_split,
        }
        if dagm_class is not None:
            record["dagm_class"] = resolved_class
        records.append(record)

    return records


def stratified_train_val_split(
    records: Iterable[dict[str, str | int]],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[dict[str, str | int]], list[dict[str, str | int]]]:
    """Deterministically split training records into stratified train/val subsets.

    When ``dagm_class`` is present, stratification is performed jointly over
    ``(dagm_class, label)`` so every texture class keeps the same train/val ratio.
    """
    if not 0.0 < val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")

    strata: dict[tuple[str, int], list[dict[str, str | int]]] = {}
    for record in records:
        label = int(record["label"])
        if label not in LABEL_NAMES:
            raise ValueError(f"Unsupported label {label!r}")
        dagm_class = str(record.get("dagm_class", ""))
        strata.setdefault((dagm_class, label), []).append(dict(record))

    rng = random.Random(seed)
    train_records: list[dict[str, str | int]] = []
    val_records: list[dict[str, str | int]] = []

    for key in sorted(strata):
        group = sorted(strata[key], key=lambda item: str(item["sample_id"]))
        if len(group) < 2:
            raise ValueError(f"Need at least 2 samples for stratum {key} to stratify")

        rng.shuffle(group)
        val_count = max(1, min(len(group) - 1, round(len(group) * val_ratio)))
        val_records.extend(group[:val_count])
        train_records.extend(group[val_count:])

    train_records.sort(key=lambda item: (str(item.get("dagm_class", "")), str(item["sample_id"])))
    val_records.sort(key=lambda item: (str(item.get("dagm_class", "")), str(item["sample_id"])))
    return train_records, val_records


def write_manifest_csv(records: Iterable[dict[str, str | int]], output_path: Path) -> None:
    """Write dataset manifest rows to a UTF-8 CSV file (6-col Class 1 or 7-col multi-class)."""
    record_list = list(records)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    has_dagm_class = any("dagm_class" in r for r in record_list)
    fieldnames = MULTICLASS_MANIFEST_FIELDNAMES if has_dagm_class else MANIFEST_FIELDNAMES

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for record in record_list:
            row = {field: record.get(field, "") for field in fieldnames}
            writer.writerow(row)


def read_manifest_csv(csv_path: Path) -> list[dict[str, str | int]]:
    """Read a 6-column or 7-column manifest CSV file back into typed records."""
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Manifest CSV not found: {csv_path}")

    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames not in (MANIFEST_FIELDNAMES, MULTICLASS_MANIFEST_FIELDNAMES):
            raise ValueError(
                f"Unexpected CSV columns in {csv_path}: {reader.fieldnames}"
            )
        rows: list[dict[str, str | int]] = []
        for row in reader:
            row["label"] = int(row["label"])
            if "dagm_class" not in row or not row["dagm_class"]:
                inferred = _infer_dagm_class_from_path(str(row["image_path"]))
                if inferred:
                    row["dagm_class"] = inferred
            rows.append(row)
        return rows


def validate_prepared_dataset(
    project_root: Path = PROJECT_ROOT,
    raw_class_dir: Path | None = None,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    raw_class_dirs: Iterable[Path] | None = None,
    expected_classes: Iterable[int] | None = None,
) -> dict[str, object]:
    """Validate extracted files, CSV manifests, dimensions, class balance, and split isolation."""
    project_root = Path(project_root)
    processed_dir = Path(processed_dir)

    if raw_class_dirs is not None:
        dirs_to_check = [Path(p) for p in raw_class_dirs]
    elif raw_class_dir is not None:
        dirs_to_check = [Path(raw_class_dir)]
    elif expected_classes is not None:
        validated = validate_dagm_classes(expected_classes)
        dirs_to_check = [project_root / "data" / "raw" / f"Class{c}" for c in validated]
    else:
        dirs_to_check = [project_root / "data" / "raw" / "Class1"]

    for class_dir in dirs_to_check:
        thumbs_files = [
            p for p in class_dir.rglob("*") if p.is_file() and p.name.lower() == "thumbs.db"
        ]
        if thumbs_files:
            raise AssertionError(f"Unexpected Thumbs.db files found: {thumbs_files}")

    train_rows = read_manifest_csv(processed_dir / "train.csv")
    val_rows = read_manifest_csv(processed_dir / "val.csv")
    test_rows = read_manifest_csv(processed_dir / "test.csv")

    split_map = {"train": train_rows, "val": val_rows, "test": test_rows}

    allowed_class_names = (
        {f"Class{c}" for c in validate_dagm_classes(expected_classes)}
        if expected_classes is not None
        else {f"Class{c}" for c in ALLOWED_DAGM_CLASSES}
    )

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
    per_class_summary: dict[str, dict[str, dict[str, int]]] = {}

    for split_name, rows in split_map.items():
        counts = Counter(int(r["label"]) for r in rows)
        mask_count = 0
        split_class_counts: dict[str, dict[str, int]] = {}

        for row in rows:
            label = int(row["label"])
            if label not in LABEL_NAMES or row["class_name"] != LABEL_NAMES[label]:
                raise AssertionError(f"Invalid label/class_name in {split_name}: {row}")

            dagm_class = str(row.get("dagm_class", ""))
            if dagm_class:
                if dagm_class not in allowed_class_names:
                    raise AssertionError(
                        f"Disallowed dagm_class {dagm_class!r} in {split_name}: {row}"
                    )
                cls_bucket = split_class_counts.setdefault(
                    dagm_class, {"total": 0, "non_defective": 0, "defective": 0, "masks": 0}
                )
                cls_bucket["total"] += 1
                cls_bucket["non_defective" if label == 0 else "defective"] += 1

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
                if dagm_class:
                    split_class_counts[dagm_class]["masks"] += 1
            elif mask_rel != "":
                raise AssertionError(f"Unexpected mask_path for non-defective row: {row}")

        summary_splits[split_name] = {
            "total": len(rows),
            "non_defective": counts[0],
            "defective": counts[1],
            "masks": mask_count,
        }
        per_class_summary[split_name] = dict(sorted(split_class_counts.items()))

    if expected_classes is not None:
        expected_set = {f"Class{c}" for c in validate_dagm_classes(expected_classes)}
        for split_name in ("train", "val", "test"):
            actual_set = set(per_class_summary[split_name].keys())
            if actual_set != expected_set:
                raise AssertionError(
                    f"{split_name}.csv classes {sorted(actual_set)} != expected {sorted(expected_set)}"
                )

    return {
        "splits": summary_splits,
        "per_class": per_class_summary,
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
    """Run Class 1 extraction, label parsing, stratified 80/20 split, CSV export, and validation."""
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


def prepare_multiclass_dataset(
    classes: Iterable[int] = ALLOWED_DAGM_CLASSES,
    project_root: Path = PROJECT_ROOT,
    raw_dir: Path = DEFAULT_RAW_DIR,
    processed_dir: Path = DEFAULT_MULTICLASS_PROCESSED_DIR,
    bundle_zip: Path | None = None,
    val_ratio: float = 0.2,
    seed: int = 42,
    overwrite_extract: bool = False,
) -> dict[str, object]:
    """Extract, parse, stratify by (dagm_class, label), and validate DAGM Classes 1-6."""
    validated_classes = validate_dagm_classes(classes)
    project_root = Path(project_root)
    raw_dir = Path(raw_dir)
    processed_dir = Path(processed_dir)

    extraction_by_class: dict[str, dict[str, int]] = {}
    all_train_records: list[dict[str, str | int]] = []
    all_test_records: list[dict[str, str | int]] = []
    class_dirs: list[Path] = []

    for class_id in validated_classes:
        class_name = f"Class{class_id}"
        class_dir = raw_dir / class_name
        class_dirs.append(class_dir)

        candidate_zip = bundle_zip if bundle_zip is not None else (raw_dir / f"{class_name}.zip")
        if candidate_zip.is_file():
            extraction_by_class[class_name] = extract_class_archive(
                zip_path=candidate_zip,
                raw_dir=raw_dir,
                class_id=class_id,
                overwrite=overwrite_extract,
            )
        elif (
            (class_dir / "Train" / "Label" / "Labels.txt").is_file()
            and (class_dir / "Test" / "Label" / "Labels.txt").is_file()
        ):
            extraction_by_class[class_name] = {
                "extracted_files": 0,
                "skipped_existing": 0,
                "skipped_thumbs": 0,
                "skipped_other": 0,
            }
        else:
            raise FileNotFoundError(
                f"Neither archive {candidate_zip} nor extracted directory {class_dir} was found."
            )

        all_train_records.extend(
            parse_labels_file(
                labels_path=class_dir / "Train" / "Label" / "Labels.txt",
                split_dir=class_dir / "Train",
                source_split="Train",
                project_root=project_root,
                dagm_class=class_name,
                namespace_sample_id=True,
            )
        )
        all_test_records.extend(
            parse_labels_file(
                labels_path=class_dir / "Test" / "Label" / "Labels.txt",
                split_dir=class_dir / "Test",
                source_split="Test",
                project_root=project_root,
                dagm_class=class_name,
                namespace_sample_id=True,
            )
        )

    train_split, val_split = stratified_train_val_split(
        all_train_records, val_ratio=val_ratio, seed=seed
    )

    write_manifest_csv(train_split, processed_dir / "train.csv")
    write_manifest_csv(val_split, processed_dir / "val.csv")
    write_manifest_csv(all_test_records, processed_dir / "test.csv")

    validation_summary = validate_prepared_dataset(
        project_root=project_root,
        raw_class_dirs=class_dirs,
        processed_dir=processed_dir,
        expected_classes=validated_classes,
    )
    return {
        "classes": validated_classes,
        "extraction": extraction_by_class,
        "validation": validation_summary,
        "seed": seed,
        "val_ratio": val_ratio,
        "processed_dir": str(processed_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract, split, and validate DAGM 2007 Class 1 or Classes 1-6 manifests."
    )
    parser.add_argument(
        "--classes",
        type=int,
        nargs="+",
        default=None,
        help="Optional list of DAGM classes in 1-6 (e.g., --classes 1 2 3 4 5 6).",
    )
    parser.add_argument(
        "--bundle-zip",
        type=Path,
        default=None,
        help="Optional combined archive containing multiple ClassK/ directories.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Raw dataset directory containing ClassK.zip archives.",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=None,
        help="Output manifest directory (defaults to data/processed for Class 1, or data/processed/dagm_1_6 when --classes is set).",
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
        help="Overwrite already extracted files in data/raw/ClassK/.",
    )
    args = parser.parse_args()

    if args.classes is None:
        target_processed = args.processed_dir or DEFAULT_PROCESSED_DIR
        result = prepare_dataset(
            raw_dir=args.raw_dir,
            processed_dir=target_processed,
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
    else:
        target_processed = args.processed_dir or DEFAULT_MULTICLASS_PROCESSED_DIR
        result = prepare_multiclass_dataset(
            classes=args.classes,
            raw_dir=args.raw_dir,
            processed_dir=target_processed,
            bundle_zip=args.bundle_zip,
            val_ratio=args.val_ratio,
            seed=args.seed,
            overwrite_extract=args.overwrite_extract,
        )
        val = result["validation"]
        for cls_name, ext in result["extraction"].items():
            print(
                f"{cls_name}: extracted={ext['extracted_files']}, "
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
