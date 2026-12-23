"""Render actual YOLO detections or annotations without inventing image findings."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image

from src.computer_vision.constants import CARD_DAMAGE_CLASSES


def render_detections(
    rgb: np.ndarray,
    detections: Sequence[dict[str, Any]],
) -> np.ndarray:
    """Draw model-provided boxes on a copy of the input RGB image."""
    rendered = cv2.cvtColor(rgb.copy(), cv2.COLOR_RGB2BGR)
    for detection in detections:
        x1, y1, x2, y2 = (int(round(value)) for value in detection["bbox_xyxy"])
        label = f"{detection['class_name']} {float(detection['confidence']):.2f}"
        cv2.rectangle(rendered, (x1, y1), (x2, y2), (0, 180, 0), 2)
        cv2.putText(
            rendered,
            label,
            (x1, max(18, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 180, 0),
            1,
            cv2.LINE_AA,
        )
    return cv2.cvtColor(rendered, cv2.COLOR_BGR2RGB)


def render_yolo_annotation(
    image_path: str | Path,
    label_path: str | Path,
    output_path: str | Path,
    *,
    class_names: Sequence[str] = CARD_DAMAGE_CLASSES,
) -> Path:
    """Draw saved YOLO labels for a dataset sample; no inference is involved."""
    with Image.open(image_path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    height, width = rgb.shape[:2]
    detections: list[dict[str, Any]] = []
    for line in Path(label_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        class_value, center_x, center_y, box_width, box_height = map(float, line.split())
        class_index = int(class_value)
        if (
            not class_value.is_integer()
            or class_index < 0
            or class_index >= len(class_names)
        ):
            raise ValueError("YOLO annotation contains an invalid class index.")
        x1 = (center_x - box_width / 2) * width
        y1 = (center_y - box_height / 2) * height
        x2 = (center_x + box_width / 2) * width
        y2 = (center_y + box_height / 2) * height
        detections.append(
            {
                "class_name": class_names[class_index],
                "confidence": 1.0,
                "bbox_xyxy": [x1, y1, x2, y2],
            }
        )
    rendered = render_detections(rgb, detections)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rendered).save(destination)
    return destination
