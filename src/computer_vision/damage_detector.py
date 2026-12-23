"""Optional YOLO damage inference with an explicit unavailable-model response."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.computer_vision.constants import CARD_DAMAGE_CLASSES
from src.computer_vision.image_validator import (
    EvidenceStore,
    ImageValidationError,
    validate_image,
)
from src.computer_vision.severity_assessment import assess_visible_damage_extent


class VehicleDamageDetector:
    """Load only a verified damage-specific model; never download weights implicitly."""

    def __init__(
        self,
        weights_path: str | Path | None,
        metadata_path: str | Path | None = None,
        *,
        evidence_store: EvidenceStore | None = None,
        confidence_threshold: float = 0.25,
        image_size: int = 640,
    ) -> None:
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between zero and one.")
        if image_size <= 0:
            raise ValueError("image_size must be positive.")
        self.weights_path = Path(weights_path).expanduser() if weights_path else None
        self.metadata_path = Path(metadata_path).expanduser() if metadata_path else None
        self.evidence_store = evidence_store
        self.confidence_threshold = confidence_threshold
        self.image_size = image_size
        self._model: Any | None = None
        self._class_names: tuple[str, ...] = ()
        self._model_version: str | None = None
        self._unavailable_reason = "A trained damage-specific model is not configured."
        self._load_model()

    @property
    def model_available(self) -> bool:
        return self._model is not None

    @property
    def model_version(self) -> str | None:
        return self._model_version

    def _load_model(self) -> None:
        if self.weights_path is None or not self.weights_path.is_file():
            return
        if self.metadata_path is None or not self.metadata_path.is_file():
            self._unavailable_reason = "Damage-model metadata is missing."
            return
        try:
            metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            self._unavailable_reason = "Damage-model metadata is unreadable."
            return
        class_names = metadata.get("class_names")
        if tuple(class_names or ()) != CARD_DAMAGE_CLASSES:
            self._unavailable_reason = "Model metadata does not match the approved damage classes."
            return

        try:
            from ultralytics import YOLO
        except ImportError:
            self._unavailable_reason = "Ultralytics is not installed in this environment."
            return
        try:
            model = YOLO(str(self.weights_path))
        except (OSError, RuntimeError, ValueError):
            self._unavailable_reason = "Damage-model weights could not be loaded."
            return

        model_names = getattr(model, "names", None)
        if isinstance(model_names, dict):
            ordered_names = tuple(
                str(model_names[index]).casefold()
                for index in sorted(model_names)
            )
        elif isinstance(model_names, (list, tuple)):
            ordered_names = tuple(str(name).casefold() for name in model_names)
        else:
            self._unavailable_reason = "Loaded model does not expose a recognized class schema."
            return
        expected_names = tuple(name.casefold() for name in CARD_DAMAGE_CLASSES)
        if ordered_names != expected_names:
            self._unavailable_reason = (
                "Loaded weights are not a damage-specific model with the approved class order."
            )
            return
        self._model = model
        self._class_names = CARD_DAMAGE_CLASSES
        self._model_version = str(metadata.get("model_version") or "unversioned_damage_model")
        self._unavailable_reason = ""

    def detect(
        self,
        image_source: str | Path | bytes | bytearray | memoryview,
        *,
        filename: str | None = None,
        claim_id: str | None = None,
    ) -> dict[str, Any]:
        """Return detections or an honest unavailable/invalid status."""
        try:
            validated = validate_image(image_source, filename=filename)
        except ImageValidationError as error:
            return {
                "status": error.status,
                "model_available": self.model_available,
                "model_version": self.model_version,
                "damage_detected": None,
                "detection_count": 0,
                "detections": [],
                "image_quality": None,
                "severity": {
                    "status": "severity_unavailable",
                    "severity": None,
                    "severity_scale": None,
                },
                "annotated_image_reference": None,
                "message": str(error),
                "limitations": [
                    "Invalid image input is not evidence that vehicle damage is absent."
                ],
            }

        image_quality = {
            "width": validated.width,
            "height": validated.height,
            "blur_score": validated.blur_score,
            "mean_brightness": validated.mean_brightness,
            "warnings": list(validated.quality_warnings),
        }
        if self._model is None:
            return {
                "status": "model_unavailable",
                "model_available": False,
                "model_version": None,
                "damage_detected": None,
                "detection_count": 0,
                "detections": [],
                "image_quality": image_quality,
                "severity": assess_visible_damage_extent(
                    [],
                    validated.width,
                    validated.height,
                ),
                "annotated_image_reference": None,
                "message": self._unavailable_reason,
                "limitations": [
                    "No detections were generated because no verified damage-specific weights are available.",
                    "Absence of a detection must not be interpreted as an undamaged vehicle.",
                ],
            }

        results = self._model.predict(
            source=validated.rgb,
            conf=self.confidence_threshold,
            imgsz=self.image_size,
            verbose=False,
        )
        if not results:
            raise RuntimeError("The damage model returned no inference result.")
        result = results[0]
        boxes = getattr(result, "boxes", None)
        detections: list[dict[str, Any]] = []
        if boxes is not None:
            coordinates = boxes.xyxy.detach().cpu().numpy()
            class_ids = boxes.cls.detach().cpu().numpy().astype(int)
            confidences = boxes.conf.detach().cpu().numpy()
            for coordinates_row, class_id, confidence in zip(
                coordinates,
                class_ids,
                confidences,
                strict=True,
            ):
                if class_id < 0 or class_id >= len(self._class_names):
                    raise RuntimeError("The damage model returned an unknown class ID.")
                x1, y1, x2, y2 = (float(value) for value in coordinates_row)
                detections.append(
                    {
                        "class_id": int(class_id),
                        "class_name": self._class_names[class_id],
                        "confidence": float(confidence),
                        "bbox_xyxy": [x1, y1, x2, y2],
                    }
                )

        annotated_reference: str | None = None
        if detections and self.evidence_store is not None and claim_id:
            annotated_bgr = result.plot()
            success, encoded = cv2.imencode(".png", annotated_bgr)
            if not success:
                raise RuntimeError("OpenCV could not encode the annotated image.")
            encoded_bytes = encoded.tobytes()
            annotated_image = validate_image(encoded_bytes, filename="annotated.png")
            annotated_path = self.evidence_store.store(
                claim_id,
                encoded_bytes,
                annotated_image,
                "annotated",
            )
            annotated_reference = str(annotated_path)

        return {
            "status": "ok",
            "model_available": True,
            "model_version": self.model_version,
            "damage_detected": bool(detections),
            "detection_count": len(detections),
            "detections": detections,
            "image_quality": image_quality,
            "severity": assess_visible_damage_extent(
                detections,
                validated.width,
                validated.height,
            ),
            "annotated_image_reference": annotated_reference,
            "message": "Visual detections are research observations, not proof of fraud.",
            "limitations": [
                "The model may miss damage, and a detection does not establish cause, timing, or fraud.",
                "Severity is not inferred by the damage detector.",
            ],
        }
