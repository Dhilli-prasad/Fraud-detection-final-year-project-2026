"""Minimal image preparation; no damage-altering augmentation is used at inference."""

from __future__ import annotations

import cv2
import numpy as np


def resize_for_alignment(rgb: np.ndarray, max_side: int = 1600) -> np.ndarray:
    """Resize large images for feature matching while preserving aspect ratio."""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected an RGB image with three channels.")
    if max_side <= 0:
        raise ValueError("max_side must be positive.")
    height, width = rgb.shape[:2]
    largest = max(height, width)
    if largest <= max_side:
        return np.ascontiguousarray(rgb)
    scale = max_side / largest
    resized = cv2.resize(
        rgb,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )
    return np.ascontiguousarray(resized)


def bounding_box_area_fraction(
    xyxy: tuple[float, float, float, float],
    image_width: int,
    image_height: int,
) -> float:
    """Describe the box's share of the image; this is not a severity score."""
    if image_width <= 0 or image_height <= 0:
        raise ValueError("Image dimensions must be positive.")
    x1, y1, x2, y2 = xyxy
    width = max(0.0, min(float(image_width), x2) - max(0.0, x1))
    height = max(0.0, min(float(image_height), y2) - max(0.0, y1))
    return float((width * height) / (image_width * image_height))
