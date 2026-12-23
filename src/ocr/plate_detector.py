"""Lazy, local-only number-plate detection with no implicit weight downloads."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.computer_vision.image_validator import ImageValidationError, validate_image
from src.ocr.plate_preprocessing import crop_plate

ALLOWED_PLATE_CLASS_NAMES = frozenset({"license_plate", "licenseplate", "licence_plate", "licenceplate", "number_plate", "numberplate", "registration_plate", "registrationplate"})


class PlateDetector:
    """Load only an explicitly configured local plate-specific Ultralytics checkpoint."""

    def __init__(
        self,
        weights_path: str | Path | None,
        metadata_path: str | Path | None = None,
        *,
        confidence_threshold: float = 0.25,
        image_size: int = 640,
        padding_fraction: float = 0.03,
        model_factory: Callable[[str], Any] | None = None,
    ) -> None:
        if not 0 <= confidence_threshold <= 1 or image_size <= 0:
            raise ValueError("confidence_threshold must be in [0, 1] and image_size positive")
        if not 0 <= padding_fraction <= 0.25:
            raise ValueError("padding_fraction must be in [0, 0.25]")
        self.weights_path = Path(weights_path).expanduser() if weights_path else None
        self.metadata_path = Path(metadata_path).expanduser() if metadata_path else None
        self.confidence_threshold = confidence_threshold
        self.image_size = image_size
        self.padding_fraction = padding_fraction
        self.model_factory = model_factory
        self._model: Any | None = None
        self._model_version: str | None = None
        self._metadata: dict[str, Any] | None = None
        self._load_error: str | None = None

    @property
    def model_version(self) -> str | None:
        return self._model_version

    def _load(self) -> bool:
        if self._model is not None:
            return True
        if self._load_error:
            return False
        if self.weights_path is None or not self.weights_path.is_file():
            self._load_error = "Plate-specific detector weights are not configured or missing."
            return False
        if self.metadata_path is None or not self.metadata_path.is_file():
            self._load_error = "Plate-detector metadata is missing."
            return False
        try:
            metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            self._load_error = "Plate-detector metadata is unreadable."
            return False
        if metadata.get("task") != "number_plate_detection":
            self._load_error = "Metadata does not identify a number-plate detector."
            return False
        names = metadata.get("class_names")
        if not isinstance(names, list) or len(names) != 1 or str(names[0]).casefold() not in ALLOWED_PLATE_CLASS_NAMES:
            self._load_error = "Metadata must declare exactly one plate-specific class."
            return False
        try:
            if self.model_factory is not None:
                model = self.model_factory(str(self.weights_path))
            else:
                from ultralytics import YOLO

                model = YOLO(str(self.weights_path))
        except ImportError:
            self._load_error = "Ultralytics is not installed."
            return False
        except (OSError, RuntimeError, ValueError) as error:
            self._load_error = f"Local plate weights could not be loaded: {type(error).__name__}."
            return False
        model_names = getattr(model, "names", None)
        values = list(model_names.values()) if isinstance(model_names, dict) else list(model_names or [])
        if len(values) != 1 or str(values[0]).casefold() not in ALLOWED_PLATE_CLASS_NAMES:
            self._load_error = "Loaded checkpoint is not verified as a plate-specific detector."
            return False
        self._model = model
        self._model_version = str(metadata.get("model_version") or "unversioned_plate_detector")
        self._metadata = metadata
        return True

    def crop(self, image_rgb: np.ndarray, bbox_xyxy: tuple[float, float, float, float]) -> np.ndarray:
        """Return an independent plate crop from the original RGB image."""
        return crop_plate(image_rgb, bbox_xyxy, padding_fraction=self.padding_fraction)

    def detect(self, source: str | Path | bytes | bytearray | memoryview, *, filename: str | None = None) -> dict[str, Any]:
        try:
            image = validate_image(source, filename=filename)
        except ImageValidationError as error:
            return {"status": error.status, "detections": [], "image_quality_warnings": [], "model_version": self.model_version, "message": str(error)}
        quality = list(image.quality_warnings)
        if not self._load():
            return {"status": "model_unavailable", "detections": [], "image_quality_warnings": quality, "model_version": None, "message": self._load_error}
        try:
            results = self._model.predict(source=image.rgb, conf=self.confidence_threshold, imgsz=self.image_size, verbose=False)
        except (OSError, RuntimeError, ValueError) as error:
            return {"status": "inference_error", "detections": [], "image_quality_warnings": quality, "model_version": self._model_version, "message": f"Detector inference failed: {type(error).__name__}."}
        if not results:
            return {"status": "inference_error", "detections": [], "image_quality_warnings": quality, "model_version": self._model_version, "message": "Detector returned no result object."}
        boxes = getattr(results[0], "boxes", None)
        detections: list[dict[str, Any]] = []
        if boxes is not None:
            coordinates = boxes.xyxy.detach().cpu().numpy()
            confidences = boxes.conf.detach().cpu().numpy()
            classes = boxes.cls.detach().cpu().numpy().astype(int)
            for bbox, confidence, class_id in zip(coordinates, confidences, classes, strict=True):
                if class_id != 0:
                    continue
                coords = tuple(float(number) for number in bbox)
                if len(coords) != 4 or not np.isfinite(coords).all():
                    continue
                x1, y1, x2, y2 = coords
                if x2 <= x1 or y2 <= y1:
                    continue
                crop = self.crop(image.rgb, coords)
                detections.append({
                    "class_name": "license_plate",
                    "confidence": float(confidence),
                    "bbox_xyxy": [x1, y1, x2, y2],
                    "crop_width": int(crop.shape[1]),
                    "crop_height": int(crop.shape[0]),
                })
        detections.sort(key=lambda item: item["confidence"], reverse=True)
        status = "plate_not_visible" if not detections else "multiple_plates_detected" if len(detections) > 1 else "ok"
        return {"status": status, "detections": detections, "image_quality_warnings": quality, "model_version": self._model_version, "image_sha256": image.sha256, "message": "Multiple candidates are preserved; no plate is selected automatically." if len(detections) > 1 else None}

    def crop_from_source(self, source: str | Path | bytes | bytearray | memoryview, bbox_xyxy: tuple[float, float, float, float], *, filename: str | None = None) -> np.ndarray:
        """Validate and crop a source image for manual or detector-guided review."""
        validated = validate_image(source, filename=filename)
        return self.crop(validated.rgb, bbox_xyxy)
