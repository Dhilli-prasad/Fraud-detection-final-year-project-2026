"""Audit image datasets while keeping the final test split out of routine checks."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

from src.computer_vision.constants import CARD_DAMAGE_CLASSES, SUPPORTED_IMAGE_FORMATS
from src.data_exploration.annotation_validator import validate_yolo_annotations
from src.computer_vision.visualization import render_yolo_annotation


def _difference_hash(path: Path) -> int:
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("L").resize((9, 8)), dtype=np.uint8)
    bits = pixels[:, 1:] > pixels[:, :-1]
    value = 0
    for bit in bits.flat:
        value = (value << 1) | int(bit)
    return value


def _relative_digest(path: Path, root: Path) -> str:
    return hashlib.sha256(path.relative_to(root).as_posix().encode("utf-8")).hexdigest()[:16]


def _group_manifest_leaks(
    manifest_path: Path | None,
    known_splits: set[str],
) -> tuple[int, str]:
    if manifest_path is None or not manifest_path.is_file():
        return 0, "Group metadata is absent; vehicle/event-level split leakage is unverified."
    group_splits: dict[str, set[str]] = defaultdict(set)
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"image_path", "group_id"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError("Group manifest must contain image_path and group_id columns.")
        for row in reader:
            image_path = Path(row["image_path"])
            if len(image_path.parts) < 2:
                continue
            split = image_path.parts[0]
            group_id = row["group_id"].strip()
            if split in known_splits and group_id:
                group_splits[hashlib.sha256(group_id.encode("utf-8")).hexdigest()].add(split)
    leak_count = sum(len(splits) > 1 for splits in group_splits.values())
    return leak_count, "Group identifiers were hashed before comparison."


def audit_vehicle_damage_dataset(
    dataset_root: str | Path,
    *,
    class_names: Sequence[str] = CARD_DAMAGE_CLASSES,
    group_manifest: str | Path | None = None,
    include_test: bool = False,
    near_duplicate_distance: int = 4,
) -> dict[str, Any]:
    """Audit train/validation images, labels, class counts, and split leakage."""
    if not 0 <= near_duplicate_distance <= 64:
        raise ValueError("near_duplicate_distance must be between 0 and 64.")
    root = Path(dataset_root).resolve()
    split_names = ["train", "val"] + (["test"] if include_test else [])
    split_results: dict[str, dict[str, Any]] = {}
    image_records: list[dict[str, Any]] = []
    image_count = 0
    all_valid = True
    class_counts: Counter[str] = Counter()
    class_counts_by_split: dict[str, Counter[str]] = {}

    for split in split_names:
        images_root = root / "images" / split
        labels_root = root / "labels" / split
        image_paths = sorted(
            path
            for path in images_root.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_FORMATS
        ) if images_root.is_dir() else []
        yolo_report = validate_yolo_annotations(images_root, labels_root, len(class_names))
        bad_images = 0
        sizes: list[tuple[int, int]] = []
        for image_path in image_paths:
            try:
                with Image.open(image_path) as image:
                    image.verify()
                with Image.open(image_path) as image:
                    sizes.append((int(image.width), int(image.height)))
                digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
                image_records.append(
                    {
                        "path": image_path,
                        "split": split,
                        "sha256": digest,
                        "difference_hash": _difference_hash(image_path),
                        "path_digest": _relative_digest(image_path, root),
                    }
                )
            except (OSError, ValueError, Image.DecompressionBombError):
                bad_images += 1
        label_paths = (
            sorted(path for path in labels_root.rglob("*.txt") if path.is_file())
            if labels_root.is_dir()
            else []
        )
        split_counts: Counter[str] = Counter()
        class_counts_by_split[split] = split_counts
        explicit_empty_labels = 0
        for label_path in label_paths:
            try:
                label_lines = [
                    line
                    for line in label_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
            except (OSError, UnicodeError):
                continue
            if not label_lines:
                explicit_empty_labels += 1
            for line in label_lines:
                parts = line.split()
                if len(parts) == 5:
                    try:
                        class_index = int(parts[0])
                    except ValueError:
                        continue
                    if 0 <= class_index < len(class_names):
                        class_counts[class_names[class_index]] += 1
                        split_counts[class_names[class_index]] += 1
        missing_labels = len(yolo_report["missing_annotation_files"])
        invalid_labels = len(yolo_report["invalid_annotations"])
        split_valid = (
            bad_images == 0
            and missing_labels == 0
            and invalid_labels == 0
            and bool(image_paths)
        )
        all_valid = all_valid and split_valid
        image_count += len(image_paths)
        split_results[split] = {
            "image_count": len(image_paths),
            "annotation_files": yolo_report["annotation_files_found"],
            "label_file_coverage": (
                yolo_report["annotation_files_found"] / len(image_paths)
                if image_paths
                else None
            ),
            "bounding_boxes_valid": yolo_report["bounding_boxes_valid"],
            "explicit_empty_label_files": explicit_empty_labels,
            "images_missing_label_files": missing_labels,
            "invalid_annotations": invalid_labels,
            "unreadable_images": bad_images,
            "resolution_min": (
                [min(width for width, _ in sizes), min(height for _, height in sizes)]
                if sizes
                else None
            ),
            "resolution_max": (
                [max(width for width, _ in sizes), max(height for _, height in sizes)]
                if sizes
                else None
            ),
            "valid_for_review": split_valid,
        }

    exact_duplicate_groups: dict[str, set[str]] = defaultdict(set)
    for record in image_records:
        exact_duplicate_groups[record["sha256"]].add(record["split"])
    cross_split_exact_duplicates = sum(
        len(splits) > 1 for splits in exact_duplicate_groups.values()
    )
    cross_split_near_duplicates: list[dict[str, str]] = []
    for index, first in enumerate(image_records):
        for second in image_records[index + 1 :]:
            if first["split"] == second["split"] or first["sha256"] == second["sha256"]:
                continue
            distance = (first["difference_hash"] ^ second["difference_hash"]).bit_count()
            if distance <= near_duplicate_distance:
                cross_split_near_duplicates.append(
                    {
                        "first_image_digest": first["path_digest"],
                        "second_image_digest": second["path_digest"],
                        "difference_hash_distance": str(distance),
                    }
                )

    manifest = Path(group_manifest) if group_manifest is not None else None
    group_metadata_available = manifest is not None and manifest.is_file()
    group_leaks, group_note = _group_manifest_leaks(
        manifest,
        set(split_names),
    )
    counts = {name: int(class_counts.get(name, 0)) for name in class_names}
    positive_counts = [count for count in counts.values() if count > 0]
    class_imbalance_ratio = (
        max(positive_counts) / min(positive_counts) if len(positive_counts) >= 2 else None
    )
    if image_count == 0:
        dataset_status = "dataset_unavailable"
    elif (
        not all_valid
        or cross_split_exact_duplicates
        or cross_split_near_duplicates
        or group_leaks
    ):
        dataset_status = "audit_failed"
    elif not group_metadata_available:
        dataset_status = "audit_passed_with_limitations"
    else:
        dataset_status = "audit_passed"
    return {
        "dataset_status": dataset_status,
        "dataset_root_name": root.name,
        "audited_splits": split_names,
        "test_split_audited": include_test,
        "test_split_deferred": not include_test,
        "image_count": image_count,
        "class_names": list(class_names),
        "class_instance_counts": counts,
        "class_instance_counts_by_split": {
            split: {name: int(values.get(name, 0)) for name in class_names}
            for split, values in class_counts_by_split.items()
        },
        "class_imbalance_ratio_max_to_min_nonzero": class_imbalance_ratio,
        "split_results": split_results,
        "cross_split_exact_duplicate_groups": cross_split_exact_duplicates,
        "cross_split_near_duplicate_pairs": cross_split_near_duplicates,
        "cross_split_group_leak_count": group_leaks,
        "group_metadata_note": group_note,
        "empty_annotation_policy": (
            "Empty label files are counted but are not interpreted as verified negatives."
        ),
        "class_counts_are_instance_counts": True,
    }


def render_dataset_annotation_samples(
    dataset_root: str | Path,
    output_directory: str | Path,
    *,
    splits: Sequence[str] = ("train", "val"),
    samples_per_split: int = 3,
    allow_test_access: bool = False,
) -> list[str]:
    """Render a few labeled train/val images; test access needs an explicit opt-in."""
    if samples_per_split <= 0:
        raise ValueError("samples_per_split must be positive.")
    if "test" in splits and not allow_test_access:
        raise PermissionError("Test annotations are deferred until model settings are frozen.")
    if any(split not in {"train", "val", "test"} for split in splits):
        raise ValueError("Only train, val, or explicitly authorized test splits are supported.")
    root = Path(dataset_root).resolve()
    output_root = Path(output_directory)
    generated: list[str] = []
    for split in splits:
        images_root = root / "images" / split
        labels_root = root / "labels" / split
        image_paths = sorted(
            path
            for path in images_root.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_FORMATS
        ) if images_root.is_dir() else []
        rendered_count = 0
        for image_path in image_paths:
            relative = image_path.relative_to(images_root)
            label_path = labels_root / relative.with_suffix(".txt")
            if not label_path.is_file():
                continue
            label_content = label_path.read_text(encoding="utf-8").strip()
            if not label_content:
                continue
            output_root.mkdir(parents=True, exist_ok=True)
            sample_index = rendered_count + 1
            destination = output_root / f"{split}_annotation_{sample_index:02d}.png"
            while destination.exists():
                sample_index += 1
                destination = output_root / f"{split}_annotation_{sample_index:02d}.png"
            render_yolo_annotation(image_path, label_path, destination)
            generated.append(destination.name)
            rendered_count += 1
            if rendered_count >= samples_per_split:
                break
    return generated


def write_audit_report(
    report: dict[str, Any],
    output_path: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Write aggregate audit findings to JSON."""
    destination = Path(output_path)
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite an existing audit report: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", default="datasets/processed/vehicle_damage")
    parser.add_argument(
        "--output",
        default="reports/computer_vision/dataset_audit/dataset_audit.json",
    )
    parser.add_argument("--group-manifest")
    parser.add_argument(
        "--visualization-directory",
        default="reports/computer_vision/dataset_audit/plots",
    )
    parser.add_argument(
        "--include-test",
        action="store_true",
        help="Only use after model and inference settings have been frozen.",
    )
    args = parser.parse_args(argv)
    report = audit_vehicle_damage_dataset(
        args.dataset_root,
        group_manifest=args.group_manifest,
        include_test=args.include_test,
    )
    if report["image_count"] and report["dataset_status"] != "audit_failed":
        report["annotation_visualizations"] = render_dataset_annotation_samples(
            args.dataset_root,
            args.visualization_directory,
            splits=report["audited_splits"],
            allow_test_access=args.include_test,
        )
    else:
        report["annotation_visualizations"] = []
    output = write_audit_report(report, args.output)
    print(f"Dataset status: {report['dataset_status']}")
    print(f"Images audited: {report['image_count']}")
    print(f"Test split audited: {report['test_split_audited']}")
    print(f"Audit report: {output}")
    return (
        0
        if report["dataset_status"]
        in {"audit_passed", "audit_passed_with_limitations"}
        else 2
    )


if __name__ == "__main__":
    raise SystemExit(main())
