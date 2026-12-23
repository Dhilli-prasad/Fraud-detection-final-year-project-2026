"""Selectable OpenCV plate-crop preprocessing; originals are never overwritten."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

PREPROCESSING_METHODS = ("original", "grayscale", "clahe", "denoise", "adaptive_threshold", "deskew")


def _validate_rgb(image: np.ndarray) -> np.ndarray:
    if not isinstance(image, np.ndarray) or image.ndim not in (2, 3) or image.size == 0:
        raise ValueError("plate image must be a non-empty 2D or 3D NumPy array")
    if image.ndim == 3 and image.shape[2] not in (3, 4):
        raise ValueError("plate image must have 3 RGB or 4 RGBA channels")
    if image.dtype != np.uint8:
        raise ValueError("plate image must use uint8 pixel values")
    return np.ascontiguousarray(image)


def rectify_plate_perspective(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Rectify a plate using four ordered corners: top-left, top-right, bottom-right, bottom-left."""
    source = _validate_rgb(image)
    points = np.asarray(corners, dtype=np.float32)
    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise ValueError("corners must be four finite x/y points")
    tl, tr, br, bl = points
    width = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
    height = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
    if width < 2 or height < 2:
        raise ValueError("plate corner geometry is degenerate")
    target = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    transform = cv2.getPerspectiveTransform(points, target)
    return cv2.warpPerspective(source, transform, (int(round(width)), int(round(height))))


def preprocess_plate(
    image: np.ndarray,
    method: str = "original",
    *,
    target_height: int = 96,
    clahe_clip_limit: float = 2.0,
    clahe_tile_grid: tuple[int, int] = (8, 8),
    adaptive_block_size: int = 31,
    adaptive_constant: float = 9.0,
) -> np.ndarray:
    """Apply one explicitly selected transform and return a new array."""
    source = _validate_rgb(image)
    if method not in PREPROCESSING_METHODS:
        raise ValueError(f"method must be one of {PREPROCESSING_METHODS}")
    if target_height <= 0 or adaptive_block_size < 3 or adaptive_block_size % 2 == 0:
        raise ValueError("target_height must be positive and adaptive_block_size odd and >= 3")
    if method == "original":
        result = source.copy()
    else:
        gray = source if source.ndim == 2 else cv2.cvtColor(source[:, :, :3], cv2.COLOR_RGB2GRAY)
        if method == "grayscale":
            result = gray.copy()
        elif method == "clahe":
            result = cv2.createCLAHE(clipLimit=clahe_clip_limit, tileGridSize=clahe_tile_grid).apply(gray)
        elif method == "denoise":
            result = cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)
        elif method == "adaptive_threshold":
            result = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, adaptive_block_size, adaptive_constant)
        else:
            binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
            coordinates = cv2.findNonZero(binary)
            result = source.copy()
            if coordinates is not None and len(coordinates) >= 8:
                angle = cv2.minAreaRect(coordinates)[-1]
                angle = -(90 + angle) if angle < -45 else -angle
                if abs(angle) <= 20:
                    center = (source.shape[1] / 2, source.shape[0] / 2)
                    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
                    result = cv2.warpAffine(source, matrix, (source.shape[1], source.shape[0]), borderMode=cv2.BORDER_REPLICATE)
    height, width = result.shape[:2]
    if height != target_height:
        target_width = max(1, round(width * target_height / height))
        result = cv2.resize(result, (target_width, target_height), interpolation=cv2.INTER_CUBIC if target_height > height else cv2.INTER_AREA)
    return np.ascontiguousarray(result)


def compare_preprocessing_variants(image: np.ndarray, methods: tuple[str, ...] = PREPROCESSING_METHODS) -> dict[str, np.ndarray]:
    """Return deterministic variants for labelled validation experiments; no winner is assumed."""
    return {method: preprocess_plate(image, method) for method in methods}


def crop_plate(image: np.ndarray, bbox_xyxy: tuple[float, float, float, float], *, padding_fraction: float = 0.03) -> np.ndarray:
    """Crop a detected plate with bounded proportional padding."""
    source = _validate_rgb(image)
    if not 0 <= padding_fraction <= 0.25:
        raise ValueError("padding_fraction must be between zero and 0.25")
    x1, y1, x2, y2 = (float(value) for value in bbox_xyxy)
    if not np.isfinite([x1, y1, x2, y2]).all() or x2 <= x1 or y2 <= y1:
        raise ValueError("bbox_xyxy must be finite with positive area")
    pad_x, pad_y = (x2 - x1) * padding_fraction, (y2 - y1) * padding_fraction
    left = max(0, int(np.floor(x1 - pad_x)))
    top = max(0, int(np.floor(y1 - pad_y)))
    right = min(source.shape[1], int(np.ceil(x2 + pad_x)))
    bottom = min(source.shape[0], int(np.ceil(y2 + pad_y)))
    if right <= left or bottom <= top:
        raise ValueError("bbox does not intersect image")
    return source[top:bottom, left:right].copy()
