"""Lazy CPU EasyOCR wrapper; absent weights stay unavailable without downloads."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Callable

import numpy as np
import cv2

from src.ocr.plate_preprocessing import PREPROCESSING_METHODS, preprocess_plate
from src.ocr.registration_normalizer import normalize_registration
from src.ocr.registration_validator import validate_indian_registration


class OcrService:
    """English alphanumeric recognition with explicit model and confidence states."""

    def __init__(
        self,
        model_directory: str | Path,
        *,
        required_weights: tuple[str, ...] = ("english_g2.pth",),
        confidence_threshold: float = 0.55,
        preprocessing_method: str = "original",
        reader_factory: Callable[..., Any] | None = None,
    ) -> None:
        if not 0 <= confidence_threshold <= 1:
            raise ValueError("confidence_threshold must be in [0, 1]")
        if preprocessing_method not in PREPROCESSING_METHODS:
            raise ValueError("Unsupported plate preprocessing method")
        self.model_directory = Path(model_directory).expanduser().resolve()
        self.required_weights = tuple(required_weights)
        self.confidence_threshold = confidence_threshold
        self.preprocessing_method = preprocessing_method
        self.reader_factory = reader_factory
        self._reader: Any | None = None
        self._reader_error: str | None = None
        self._lock = threading.Lock()

    @property
    def model_version(self) -> str | None:
        if not self._weights_available():
            return None
        return "easyocr-en-local"

    def _weights_available(self) -> bool:
        return bool(self.required_weights) and all((self.model_directory / name).is_file() for name in self.required_weights)

    def _get_reader(self) -> Any | None:
        if self._reader is not None:
            return self._reader
        if self._reader_error:
            return None
        with self._lock:
            if self._reader is not None:
                return self._reader
            if not self._weights_available():
                self._reader_error = "Required local EasyOCR English model weights are missing."
                return None
            try:
                if self.reader_factory is not None:
                    reader = self.reader_factory(["en"], gpu=False, detector=False, model_storage_directory=str(self.model_directory), user_network_directory=str(self.model_directory / "user_network"), download_enabled=False, verbose=False)
                else:
                    import easyocr

                    reader = easyocr.Reader(["en"], gpu=False, detector=False, model_storage_directory=str(self.model_directory), user_network_directory=str(self.model_directory / "user_network"), download_enabled=False, verbose=False)
            except ImportError:
                self._reader_error = "EasyOCR is not installed."
                return None
            except (OSError, RuntimeError, ValueError) as error:
                self._reader_error = f"EasyOCR reader could not be initialized: {type(error).__name__}."
                return None
            self._reader = reader
            return reader

    def recognize(self, crop_rgb: np.ndarray, *, preprocessing_method: str | None = None) -> dict[str, Any]:
        """Recognize a one-line or two-line crop while preserving the raw OCR output."""
        if not isinstance(crop_rgb, np.ndarray) or crop_rgb.ndim not in (2, 3) or crop_rgb.size == 0 or crop_rgb.dtype != np.uint8:
            return {"status": "unreadable", "raw_text": "", "normalized": "", "confidence": 0.0, "alternatives": [], "manual_confirmation_required": True, "message": "Plate crop is empty or invalid."}
        if crop_rgb.ndim == 3 and crop_rgb.shape[2] not in (3, 4):
            return {"status": "unreadable", "raw_text": "", "normalized": "", "confidence": 0.0, "alternatives": [], "manual_confirmation_required": True, "message": "Plate crop must be RGB or RGBA."}
        method = preprocessing_method or self.preprocessing_method
        try:
            prepared = preprocess_plate(crop_rgb, method)
        except (ValueError, cv2.error) as error:
            return {"status": "unreadable", "raw_text": "", "normalized": "", "confidence": 0.0, "alternatives": [], "manual_confirmation_required": True, "message": f"Preprocessing failed: {type(error).__name__}."}
        reader = self._get_reader()
        if reader is None:
            return {"status": "model_unavailable", "raw_text": "", "normalized": "", "confidence": 0.0, "alternatives": [], "manual_confirmation_required": True, "model_version": None, "message": self._reader_error}
        try:
            if hasattr(reader, "recognize"):
                height, width = prepared.shape[:2]
                rows = reader.recognize(prepared, horizontal_list=[(0, width, 0, height)], free_list=[], detail=1, paragraph=False, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
            else:
                rows = reader.readtext(prepared, detail=1, paragraph=False, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
        except (OSError, RuntimeError, ValueError) as error:
            return {"status": "unreadable", "raw_text": "", "normalized": "", "confidence": 0.0, "alternatives": [], "manual_confirmation_required": True, "model_version": self.model_version, "message": f"OCR inference failed: {type(error).__name__}."}
        parsed: list[tuple[float, float, str, float]] = []
        for row in rows or []:
            if not isinstance(row, (list, tuple)) or len(row) < 3:
                continue
            polygon, text, confidence = row[0], str(row[1]), float(row[2])
            points = np.asarray(polygon, dtype=np.float32)
            center_y = float(np.mean(points[:, 1])) if points.ndim == 2 and points.shape[1] == 2 else 0.0
            center_x = float(np.mean(points[:, 0])) if points.ndim == 2 and points.shape[1] == 2 else 0.0
            if text.strip() and np.isfinite(confidence):
                parsed.append((center_y, center_x, text.strip(), float(np.clip(confidence, 0, 1))))
        parsed.sort(key=lambda item: (item[0], item[1]))
        raw_text = " ".join(item[2] for item in parsed)
        confidence = float(np.mean([item[3] for item in parsed])) if parsed else 0.0
        normalized = normalize_registration(raw_text)
        validation = validate_indian_registration(normalized["normalized"])
        status = "unreadable" if not raw_text else "low_confidence" if confidence < self.confidence_threshold else "ok"
        return {
            "status": status,
            "raw_text": raw_text,
            "normalized": normalized["normalized"],
            "confidence": confidence,
            "line_candidates": [{"raw_text": item[2], "confidence": item[3]} for item in parsed],
            "alternatives": normalized["alternatives"],
            "ambiguous_characters_present": normalized["ambiguous_characters_present"],
            "format_validation": validation,
            "preprocessing_method": method,
            "manual_confirmation_required": status != "ok" or bool(normalized["alternatives"]) or validation["status"] != "supported_format",
            "model_version": self.model_version,
            "message": None if status == "ok" else "OCR is low-confidence or unreadable; confirm manually." if status != "unreadable" else "No readable registration text was found.",
        }
