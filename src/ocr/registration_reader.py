"""Compose plate detection and OCR without choosing among multiple plates."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.computer_vision.image_validator import ImageValidationError, validate_image
from src.ocr.ocr_service import OcrService
from src.ocr.plate_detector import PlateDetector


class RegistrationReader:
    """Read all plate candidates or a user-supplied manual crop."""

    def __init__(self, detector: PlateDetector, ocr: OcrService) -> None:
        self.detector = detector
        self.ocr = ocr

    def read(
        self,
        source: str | Path | bytes | bytearray | memoryview | None = None,
        *,
        filename: str | None = None,
        manual_crop: Any | None = None,
        preprocessing_method: str | None = None,
    ) -> dict[str, Any]:
        """Return every detected candidate; a manual crop is explicitly identified."""
        if manual_crop is not None:
            try:
                crop = validate_image(manual_crop, filename=filename).rgb
            except ImageValidationError as error:
                return self._empty(error.status, str(error))
            result = self.ocr.recognize(crop, preprocessing_method=preprocessing_method)
            result.update({"detection_status": "manual_crop", "detection_source": "manual_crop", "detections": [], "image_quality_warnings": []})
            return result
        if source is None:
            return self._empty("insufficient_information", "Provide an image or manual plate crop.")
        try:
            image = validate_image(source, filename=filename)
        except ImageValidationError as error:
            return self._empty(error.status, str(error))
        detections = self.detector.detect(source, filename=filename)
        base = {
            "detection_status": detections["status"],
            "detection_source": "automated",
            "detections": detections.get("detections", []),
            "image_quality_warnings": list(image.quality_warnings),
            "detector_model_version": detections.get("model_version"),
            "image_sha256": image.sha256,
        }
        if detections["status"] == "model_unavailable":
            return {**self._empty("model_unavailable", detections.get("message", "Plate detector unavailable.")), **base}
        if detections["status"] not in {"ok", "multiple_plates_detected", "plate_not_visible"}:
            return {**self._empty(detections["status"], detections.get("message", "Plate detector could not complete inference.")), **base}
        if detections["status"] not in {"ok", "multiple_plates_detected"}:
            return {**self._empty("plate_not_visible", "No plate was detected."), **base}
        candidate_results: list[dict[str, Any]] = []
        for detection in detections["detections"]:
            crop = self.detector.crop(image.rgb, tuple(detection["bbox_xyxy"]))
            ocr_result = self.ocr.recognize(crop, preprocessing_method=preprocessing_method)
            candidate_results.append({"detection": detection, "recognition": ocr_result})
        if len(candidate_results) > 1:
            return {**self._empty("multiple_plates_detected", "Review every plate candidate; none was selected automatically."), **base, "candidates": candidate_results, "ocr_model_version": self.ocr.model_version}
        only = candidate_results[0]["recognition"]
        return {**only, **base, "candidates": candidate_results, "ocr_model_version": self.ocr.model_version}

    @staticmethod
    def _empty(status: str, message: str) -> dict[str, Any]:
        return {
            "status": status,
            "raw_text": "",
            "normalized": "",
            "confidence": 0.0,
            "alternatives": [],
            "manual_confirmation_required": True,
            "message": message,
        }
