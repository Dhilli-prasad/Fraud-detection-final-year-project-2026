"""Validation helpers for COCO JSON and YOLO text annotations."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

def validate_yolo_annotations(
    images_root: str | Path,
    labels_root: str | Path,
    class_count: int | None = None,
) -> dict[str, Any]:
    """Validate YOLO normalized boxes and report images missing label files."""
    image_directory = Path(images_root)
    labels_directory = Path(labels_root)
    supported = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    image_paths = sorted(
        path for path in image_directory.rglob("*")
        if path.is_file() and path.suffix.lower() in supported
    )
    missing: list[str] = []
    invalid: list[dict[str, Any]] = []
    annotation_files = 0
    box_count = 0

    for image_path in image_paths:
        relative = image_path.relative_to(image_directory)
        label_path = labels_directory / relative.with_suffix(".txt")
        if not label_path.is_file():
            missing.append(str(relative))
            continue
        annotation_files += 1
        try:
            lines = label_path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeError) as error:
            invalid.append({"file": str(label_path), "line": None, "reason": str(error)})
            continue

        for line_number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 5:
                invalid.append(
                    {
                        "file": str(label_path),
                        "line": line_number,
                        "reason": "Expected: class_id center_x center_y width height",
                    }
                )
                continue
            try:
                class_value = float(parts[0])
                coordinates = [float(value) for value in parts[1:]]
            except ValueError:
                invalid.append(
                    {"file": str(label_path), "line": line_number, "reason": "Non-numeric value"}
                )
                continue

            class_valid = (
                class_value >= 0
                and class_value.is_integer()
                and (class_count is None or class_value < class_count)
            )
            center_x, center_y, width, height = coordinates
            box_valid = (
                all(0.0 <= value <= 1.0 for value in coordinates)
                and width > 0
                and height > 0
                and center_x - width / 2 >= 0
                and center_y - height / 2 >= 0
                and center_x + width / 2 <= 1
                and center_y + height / 2 <= 1
            )
            if not class_valid:
                invalid.append(
                    {"file": str(label_path), "line": line_number, "reason": "Invalid class id"}
                )
            elif not box_valid:
                invalid.append(
                    {
                        "file": str(label_path),
                        "line": line_number,
                        "reason": "Bounding box must be positive and contained in image bounds",
                    }
                )
            else:
                box_count += 1

    return {
        "format": "YOLO normalized bounding boxes",
        "images_checked": len(image_paths),
        "annotation_files_found": annotation_files,
        "bounding_boxes_valid": box_count,
        "missing_annotation_files": missing,
        "invalid_annotations": invalid,
    }


def validate_coco_annotations(
    annotation_file: str | Path,
    images_root: str | Path | None = None,
) -> dict[str, Any]:
    """Validate COCO image references, category IDs, and xywh bounding boxes."""
    source = Path(annotation_file)
    with source.open("r", encoding="utf-8") as file:
        payload = json.load(file)

    if not isinstance(payload, dict) or any(
        not isinstance(payload.get(key), list)
        for key in ("images", "annotations", "categories")
    ):
        raise ValueError(
            f"Invalid COCO annotation structure in {source}: "
            "images, annotations, and categories must be lists."
        )
    if any(
        not isinstance(item, dict)
        for key in ("images", "annotations", "categories")
        for item in payload[key]
    ):
        raise ValueError(
            f"Invalid COCO annotation structure in {source}: "
            "images, annotations, and categories must contain objects."
        )
    images = payload.get("images", [])
    annotations = payload.get("annotations", [])
    categories = payload.get("categories", [])
    image_by_id = {image.get("id"): image for image in images}
    category_ids = {category.get("id") for category in categories}
    missing_images: list[str] = []
    invalid: list[dict[str, Any]] = []

    for image in images:
        file_name = image.get("file_name")
        if not file_name:
            missing_images.append("<missing file_name>")
        elif images_root is not None and not (Path(images_root) / file_name).is_file():
            missing_images.append(str(file_name))

    for annotation in annotations:
        annotation_id = annotation.get("id")
        image = image_by_id.get(annotation.get("image_id"))
        bbox = annotation.get("bbox")
        reason: str | None = None
        if image is None:
            reason = "Referenced image_id does not exist"
        elif annotation.get("category_id") not in category_ids:
            reason = "Referenced category_id does not exist"
        elif not isinstance(bbox, list) or len(bbox) != 4:
            reason = "bbox must contain [x, y, width, height]"
        else:
            try:
                x, y, width, height = [float(value) for value in bbox]
                image_width = float(image["width"])
                image_height = float(image["height"])
            except (TypeError, ValueError, KeyError):
                reason = "Bounding box or image dimensions are invalid"
            else:
                if (
                    x < 0
                    or y < 0
                    or width <= 0
                    or height <= 0
                    or image_width <= 0
                    or image_height <= 0
                    or not all(
                        math.isfinite(value)
                        for value in (x, y, width, height, image_width, image_height)
                    )
                    or x + width > image_width
                    or y + height > image_height
                ):
                    reason = "Bounding box must be positive and contained in image bounds"
        if reason:
            invalid.append({"annotation_id": annotation_id, "reason": reason})

    return {
        "format": "COCO JSON",
        "images_listed": len(images),
        "annotations_checked": len(annotations),
        "categories": [category.get("name") for category in categories],
        "missing_image_files": missing_images,
        "invalid_annotations": invalid,
    }
