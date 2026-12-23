"""Convert authorized COCO bounding boxes to YOLO labels without changing sources."""

from __future__ import annotations

import argparse
import json
import math
import shutil
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Any, Sequence

from PIL import Image

from src.computer_vision.constants import CARD_DAMAGE_CLASSES
from src.data_exploration.annotation_validator import validate_coco_annotations


def _safe_relative_image_path(file_name: str) -> Path:
    """Reject absolute paths and traversal in annotation-provided image names."""
    relative = PurePosixPath(file_name)
    if not file_name or relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unsafe COCO image path: {file_name!r}")
    if "\\" in file_name:
        raise ValueError("COCO image paths must use relative POSIX separators.")
    return Path(*relative.parts)


def _validate_coco_payload(payload: Any) -> None:
    if not isinstance(payload, dict) or any(
        not isinstance(payload.get(key), list)
        for key in ("images", "annotations", "categories")
    ):
        raise ValueError("COCO data must contain image, annotation, and category lists.")
    for key in ("images", "annotations", "categories"):
        if any(not isinstance(item, dict) for item in payload[key]):
            raise ValueError(f"Every COCO {key[:-1]} record must be an object.")
    for key, records in (
        ("image", payload["images"]),
        ("annotation", payload["annotations"]),
        ("category", payload["categories"]),
    ):
        ids = [record.get("id") for record in records]
        if any(not isinstance(value, int) or isinstance(value, bool) or value < 0 for value in ids):
            raise ValueError(f"COCO {key} IDs must be non-negative integers.")
        if len(set(ids)) != len(ids):
            raise ValueError(f"COCO {key} IDs must be unique.")


def _validate_segmentation(
    segmentation: Any,
    image_width: int,
    image_height: int,
) -> None:
    if segmentation is None:
        return
    if isinstance(segmentation, list):
        for polygon in segmentation:
            if not isinstance(polygon, list) or len(polygon) < 6 or len(polygon) % 2:
                raise ValueError("COCO segmentation polygons need at least three x/y pairs.")
            try:
                coordinates = [float(value) for value in polygon]
            except (TypeError, ValueError) as error:
                raise ValueError("COCO segmentation polygon coordinates must be numeric.") from error
            if not all(math.isfinite(value) for value in coordinates):
                raise ValueError("COCO segmentation coordinates must be finite.")
            x_coordinates = coordinates[0::2]
            y_coordinates = coordinates[1::2]
            if (
                min(x_coordinates) < 0
                or max(x_coordinates) > image_width
                or min(y_coordinates) < 0
                or max(y_coordinates) > image_height
            ):
                raise ValueError("COCO segmentation polygon lies outside image bounds.")
        return
    if isinstance(segmentation, dict):
        size = segmentation.get("size")
        counts = segmentation.get("counts")
        if (
            not isinstance(size, list)
            or len(size) != 2
            or size != [image_height, image_width]
            or not isinstance(counts, (str, list))
        ):
            raise ValueError("COCO RLE segmentation has invalid size or counts.")
        if isinstance(counts, list) and any(
            not isinstance(value, int) or value < 0 for value in counts
        ):
            raise ValueError("COCO RLE counts must be non-negative integers.")
        return
    raise ValueError("COCO segmentation must be a polygon list or an RLE object.")


def convert_coco_to_yolo(
    annotation_file: str | Path,
    images_root: str | Path,
    output_root: str | Path,
    split: str,
    *,
    class_names: Sequence[str] = CARD_DAMAGE_CLASSES,
    allow_test_access: bool = False,
    allow_unannotated_as_negative: bool = False,
    annotation_coverage_verified: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Convert one split's COCO boxes; test conversion requires an explicit opt-in."""
    if split not in {"train", "val", "test"}:
        raise ValueError("split must be 'train', 'val', or 'test'.")
    if split == "test" and not allow_test_access:
        raise PermissionError(
            "The final test split is protected; convert it only after model settings are frozen."
        )
    if allow_unannotated_as_negative and not annotation_coverage_verified:
        raise ValueError(
            "Empty labels require independently verified annotation completeness."
        )

    annotation_path = Path(annotation_file)
    source_root = Path(images_root).resolve()
    destination_root = Path(output_root)
    payload = json.loads(annotation_path.read_text(encoding="utf-8"))
    _validate_coco_payload(payload)
    for image_record in payload["images"]:
        _safe_relative_image_path(str(image_record.get("file_name", "")))
    report = validate_coco_annotations(annotation_path, source_root)
    if report["missing_image_files"] or report["invalid_annotations"]:
        raise ValueError("COCO annotation validation failed; source files were not converted.")

    categories = payload["categories"]
    category_name_to_id: dict[str, int] = {}
    for category in categories:
        name = " ".join(str(category.get("name", "")).casefold().split())
        if not name or name in category_name_to_id:
            raise ValueError("COCO category names must be non-empty and unique.")
        category_name_to_id[name] = int(category["id"])
    expected_names = [" ".join(name.casefold().split()) for name in class_names]
    if len(set(expected_names)) != len(expected_names):
        raise ValueError("class_names must be unique.")
    if set(category_name_to_id) != set(expected_names):
        raise ValueError(
            "COCO categories do not match the approved damage class vocabulary."
        )
    class_id_by_category = {
        category_id: expected_names.index(name)
        for name, category_id in category_name_to_id.items()
    }

    image_by_id: dict[Any, dict[str, Any]] = {}
    for image_record in payload["images"]:
        image_id = image_record.get("id")
        if image_id in image_by_id:
            raise ValueError("COCO image IDs must be unique.")
        image_by_id[image_id] = image_record
    annotations_by_image: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    seen_annotation_ids: set[Any] = set()
    for annotation in payload["annotations"]:
        annotation_id = annotation.get("id")
        if annotation_id in seen_annotation_ids:
            raise ValueError("COCO annotation IDs must be unique.")
        seen_annotation_ids.add(annotation_id)
        annotations_by_image[annotation["image_id"]].append(annotation)

    image_output_root = destination_root / "images" / split
    label_output_root = destination_root / "labels" / split
    class_counts: Counter[str] = Counter()
    converted_objects = 0
    converted_images = 0
    annotations_with_segmentation = 0
    annotations_without_segmentation = 0
    image_file_names: set[str] = set()

    for image_id, image_record in image_by_id.items():
        file_name = str(image_record.get("file_name", ""))
        if file_name in image_file_names:
            raise ValueError("COCO image file names must be unique within a split.")
        image_file_names.add(file_name)
        relative = _safe_relative_image_path(file_name)
        source_image = (source_root / relative).resolve()
        if not source_image.is_relative_to(source_root) or not source_image.is_file():
            raise ValueError("A COCO image path is missing or escapes the source directory.")
        try:
            with Image.open(source_image) as image:
                actual_width, actual_height = image.size
                image.verify()
        except (OSError, ValueError) as error:
            raise ValueError("A COCO image cannot be decoded safely.") from error
        image_width = int(image_record.get("width", 0))
        image_height = int(image_record.get("height", 0))
        if (image_width, image_height) != (actual_width, actual_height):
            raise ValueError("COCO dimensions do not match the image file.")

        annotations = annotations_by_image.get(image_id, [])
        if not annotations and not allow_unannotated_as_negative:
            raise ValueError(
                "At least one image has no annotations; empty labels are not assumed to be negatives."
            )
        destination_image = image_output_root / relative
        destination_label = label_output_root / relative.with_suffix(".txt")
        if not overwrite and (destination_image.exists() or destination_label.exists()):
            raise FileExistsError(
                "Conversion output already exists; choose a fresh directory or set overwrite=True."
            )
        destination_image.parent.mkdir(parents=True, exist_ok=True)
        destination_label.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_image, destination_image)

        label_lines: list[str] = []
        for annotation in annotations:
            category_id = annotation["category_id"]
            if category_id not in class_id_by_category:
                raise ValueError("An annotation references an unapproved category.")
            bbox = annotation["bbox"]
            x, y, width, height = (float(value) for value in bbox)
            values = (x, y, width, height)
            if (
                not all(math.isfinite(value) for value in values)
                or x < 0
                or y < 0
                or width <= 0
                or height <= 0
                or x + width > image_width
                or y + height > image_height
            ):
                raise ValueError("An annotation contains an invalid COCO bounding box.")
            if annotation.get("segmentation") is None:
                annotations_without_segmentation += 1
            else:
                _validate_segmentation(
                    annotation["segmentation"],
                    image_width,
                    image_height,
                )
                annotations_with_segmentation += 1
            center_x = (x + width / 2) / image_width
            center_y = (y + height / 2) / image_height
            normalized_width = width / image_width
            normalized_height = height / image_height
            class_index = class_id_by_category[category_id]
            label_lines.append(
                f"{class_index} {center_x:.6f} {center_y:.6f} "
                f"{normalized_width:.6f} {normalized_height:.6f}"
            )
            class_counts[class_names[class_index]] += 1
            converted_objects += 1

        destination_label.write_text(
            "\n".join(label_lines) + ("\n" if label_lines else ""),
            encoding="utf-8",
        )
        converted_images += 1

    return {
        "split": split,
        "images_converted": converted_images,
        "objects_converted": converted_objects,
        "class_counts": {name: class_counts.get(name, 0) for name in class_names},
        "annotations_with_segmentation": annotations_with_segmentation,
        "annotations_without_segmentation": annotations_without_segmentation,
        "source_annotations_modified": False,
        "segmentation_polygons_preserved_only_in_source": True,
        "test_split_accessed": split == "test",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument(
        "--output",
        default="datasets/processed/vehicle_damage",
    )
    parser.add_argument("--split", choices=("train", "val", "test"), required=True)
    parser.add_argument(
        "--allow-test-access",
        action="store_true",
        help="Only after model and inference settings are frozen.",
    )
    parser.add_argument("--allow-unannotated-as-negative", action="store_true")
    parser.add_argument("--annotation-coverage-verified", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    report = convert_coco_to_yolo(
        args.annotations,
        args.images,
        args.output,
        args.split,
        allow_test_access=args.allow_test_access,
        allow_unannotated_as_negative=args.allow_unannotated_as_negative,
        annotation_coverage_verified=args.annotation_coverage_verified,
        overwrite=args.overwrite,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
