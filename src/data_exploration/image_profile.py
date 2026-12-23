"""Inspect image collections, annotations, duplicates, and possible pair names."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from src.data_exploration.annotation_validator import (
    validate_coco_annotations,
    validate_yolo_annotations,
)

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SPLIT_NAMES = {"train", "training", "val", "valid", "validation", "test", "testing"}


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pair_candidate(stem: str) -> tuple[str, str] | None:
    """Extract a filename-only pre/post candidate; never assert identity."""
    match = re.search(
        r"(?i)(?:^|[_-])(before|pre|preaccident|beforeaccident|after|post|"
        r"postaccident|afteraccident)(?:[_-]|$)",
        stem,
    )
    if not match:
        return None
    marker = match.group(1).lower()
    side = "before" if marker in {"before", "pre", "preaccident", "beforeaccident"} else "after"
    normalized = (stem[: match.start()] + "_" + stem[match.end() :]).strip("_-").lower()
    return normalized, side


def _read_yolo_class_names(root: Path) -> tuple[dict[int, str], list[str]]:
    """Read class names from available YOLO YAML metadata, if present."""
    metadata_files = sorted(root.rglob("data.yaml")) + sorted(root.rglob("data.yml"))
    if not metadata_files:
        return {}, []
    try:
        import yaml
    except ImportError:
        return {}, ["PyYAML is unavailable; YOLO data.yaml class names were not read."]

    names_by_id: dict[int, str] = {}
    warnings: list[str] = []
    for metadata_path in metadata_files:
        try:
            with metadata_path.open("r", encoding="utf-8") as file:
                payload = yaml.safe_load(file)
        except (OSError, UnicodeError, yaml.YAMLError) as error:
            warnings.append(f"{metadata_path}: {error}")
            continue
        if not isinstance(payload, dict):
            continue
        names = payload.get("names")
        if isinstance(names, list):
            names_by_id = {index: str(name) for index, name in enumerate(names)}
        elif isinstance(names, dict):
            try:
                names_by_id = {int(index): str(name) for index, name in names.items()}
            except (TypeError, ValueError):
                warnings.append(f"{metadata_path}: class names must use integer IDs")
                continue
        if names_by_id:
            break
    return names_by_id, warnings


def inspect_image_dataset(dataset_root: str | Path) -> dict[str, Any]:
    """Inspect an image dataset without modifying source files."""
    root = Path(dataset_root).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"Image dataset directory not found: {root}")

    image_paths = sorted(
        path for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    format_counts: Counter[str] = Counter()
    resolution_counts: Counter[str] = Counter()
    corrupt_images: list[str] = []
    content_by_hash: dict[str, list[Path]] = defaultdict(list)
    class_counts: Counter[str] = Counter()
    candidate_pairs: dict[str, set[str]] = defaultdict(set)
    cv2_available = False
    cv2_decode_failures: list[str] = []

    try:
        import cv2
    except ImportError:
        cv2 = None
    else:
        cv2_available = True

    split_names_found: set[str] = set()
    for image_path in image_paths:
        format_counts[image_path.suffix.lower().lstrip(".")] += 1
        relative_parts = image_path.relative_to(root).parts
        split_name = next(
            (part.lower() for part in relative_parts[:-1] if part.lower() in SPLIT_NAMES),
            None,
        )
        if split_name:
            split_names_found.add(split_name)

        class_part = next(
            (
                part
                for part in relative_parts[:-1]
                if part.lower() not in SPLIT_NAMES and part.lower() not in {"images", "image"}
            ),
            "unclassified",
        )
        class_counts[class_part] += 1

        pair = _pair_candidate(image_path.stem)
        if pair:
            candidate_pairs[pair[0]].add(pair[1])

        try:
            with Image.open(image_path) as image:
                image.verify()
            with Image.open(image_path) as image:
                resolution_counts[f"{image.width}x{image.height}"] += 1
        except (OSError, UnidentifiedImageError, ValueError, Image.DecompressionBombError):
            corrupt_images.append(str(image_path.relative_to(root)))
            continue

        content_by_hash[_hash_file(image_path)].append(image_path)
        if cv2 is not None and cv2.imread(str(image_path)) is None:
            cv2_decode_failures.append(str(image_path.relative_to(root)))

    duplicate_groups = [
        [str(path.relative_to(root)) for path in paths]
        for paths in content_by_hash.values()
        if len(paths) > 1
    ]
    cross_split_duplicate_groups = [
        paths
        for paths in duplicate_groups
        if len(
            {
                next(
                    (
                        part.lower()
                        for part in Path(path).parts[:-1]
                        if part.lower() in SPLIT_NAMES
                    ),
                    None,
                )
                for path in paths
            }
        )
        > 1
    ]

    yolo_result: dict[str, Any] | None = None
    yolo_images_root = root / "images" if (root / "images").is_dir() else root
    yolo_labels_root = root / "labels"
    yolo_class_names, yolo_metadata_warnings = _read_yolo_class_names(root)
    if yolo_labels_root.is_dir():
        yolo_result = validate_yolo_annotations(
            yolo_images_root,
            yolo_labels_root,
            class_count=len(yolo_class_names) if yolo_class_names else None,
        )

    coco_results: list[dict[str, Any]] = []
    invalid_annotation_files: list[dict[str, str]] = []
    for annotation_file in sorted(root.rglob("*.json")):
        try:
            with annotation_file.open("r", encoding="utf-8") as file:
                payload = json.load(file)
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            invalid_annotation_files.append(
                {"file": str(annotation_file.relative_to(root)), "reason": str(error)}
            )
            continue
        if isinstance(payload, dict) and {"images", "annotations", "categories"} <= payload.keys():
            try:
                root_result = validate_coco_annotations(annotation_file, root)
                local_result = validate_coco_annotations(
                    annotation_file, annotation_file.parent
                )
            except ValueError as error:
                invalid_annotation_files.append(
                    {"file": str(annotation_file.relative_to(root)), "reason": str(error)}
                )
            else:
                coco_results.append(
                    min(
                        (root_result, local_result),
                        key=lambda result: len(result["missing_image_files"]),
                    )
                )

    annotation_available = yolo_result is not None or bool(coco_results)
    annotation_classes: set[str] = set()
    annotation_class_counts: Counter[str] = Counter()
    if yolo_result:
        for label_path in yolo_labels_root.rglob("*.txt"):
            try:
                for line in label_path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        raw_class_id = line.split()[0]
                        try:
                            class_id = int(float(raw_class_id))
                        except ValueError:
                            class_name = raw_class_id
                        else:
                            class_name = yolo_class_names.get(class_id, raw_class_id)
                        annotation_classes.add(class_name)
                        annotation_class_counts[class_name] += 1
            except (OSError, UnicodeError):
                continue
    for annotation_file in sorted(root.rglob("*.json")):
        try:
            with annotation_file.open("r", encoding="utf-8") as file:
                payload = json.load(file)
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue
        if (
            not isinstance(payload, dict)
            or not {"images", "annotations", "categories"} <= payload.keys()
            or any(
                not isinstance(payload.get(key), list)
                for key in ("images", "annotations", "categories")
            )
            or any(
                not isinstance(item, dict)
                for key in ("images", "annotations", "categories")
                for item in payload[key]
            )
        ):
            continue
        category_names = {
            category.get("id"): str(category.get("name", category.get("id")))
            for category in payload.get("categories", [])
        }
        for annotation in payload.get("annotations", []):
            category_name = category_names.get(
                annotation.get("category_id"),
                str(annotation.get("category_id", "<unknown>")),
            )
            annotation_classes.add(category_name)
            annotation_class_counts[category_name] += 1
    for result in coco_results:
        annotation_classes.update(
            str(category) for category in result.get("categories", []) if category is not None
        )

    severity_names = {"minor", "moderate", "severe", "low", "medium", "high"}
    severity_sources = annotation_classes | set(class_counts)
    severity_labels = sorted(
        name
        for name in severity_sources
        if re.sub(r"[^a-z]", "", name.lower()) in severity_names
    )
    pair_count = sum(
        1 for sides in candidate_pairs.values() if {"before", "after"} <= sides
    )

    return {
        "dataset_root": str(root.resolve()),
        "image_count": len(image_paths),
        "supported_formats": dict(sorted(format_counts.items())),
        "resolutions": dict(sorted(resolution_counts.items())),
        "corrupted_images": corrupt_images,
        "sha256_duplicate_groups": duplicate_groups,
        "cross_split_duplicate_groups": cross_split_duplicate_groups,
        "class_distribution_by_directory": dict(sorted(class_counts.items())),
        "class_distribution_by_annotation": dict(sorted(annotation_class_counts.items())),
        "splits_found": sorted(split_names_found),
        "annotation_availability": annotation_available,
        "invalid_annotation_files": invalid_annotation_files,
        "yolo_class_names": {str(key): value for key, value in yolo_class_names.items()},
        "annotation_metadata_warnings": yolo_metadata_warnings,
        "annotation_format_results": {
            "yolo": yolo_result,
            "coco": coco_results,
        },
        "missing_annotations": {
            "yolo_label_files": (
                yolo_result.get("missing_annotation_files", []) if yolo_result else None
            ),
            "coco_image_files": [
                missing
                for result in coco_results
                for missing in result.get("missing_image_files", [])
            ],
        },
        "invalid_bounding_boxes": {
            "yolo": (yolo_result.get("invalid_annotations", []) if yolo_result else []),
            "coco": [
                invalid
                for result in coco_results
                for invalid in result.get("invalid_annotations", [])
            ],
        },
        "severity_labels_found": severity_labels,
        "severity_label_availability": bool(severity_labels),
        "before_after_pair_candidates_from_filenames": pair_count,
        "confirmed_before_after_pairs": 0,
        "pairing_caution": (
            "Filename markers only identify possible pairs. Confirm same-vehicle "
            "identity from trusted metadata before treating any candidate as paired."
        ),
        "opencv_cross_check": (
            {
                "available": True,
                "decode_failures": cv2_decode_failures,
            }
            if cv2_available
            else {
                "available": False,
                "decode_failures": None,
                "note": "OpenCV is not installed; Pillow verification was used.",
            }
        ),
        "source_images_modified": False,
    }


def main() -> None:
    """Command-line interface for image dataset inspection."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path, help="Root directory of the image dataset")
    parser.add_argument(
        "--output",
        type=Path,
        help="Output JSON file (default: reports/eda/<folder>_image_profile.json)",
    )
    args = parser.parse_args()
    try:
        report = inspect_image_dataset(args.dataset_root)
    except FileNotFoundError as error:
        parser.error(str(error))

    output = args.output or (
        Path(__file__).resolve().parents[2]
        / "reports"
        / "eda"
        / f"{args.dataset_root.name}_image_profile.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Image quality report saved: {output}")
    print(f"Images: {report['image_count']}; corrupt: {len(report['corrupted_images'])}")


if __name__ == "__main__":
    main()
