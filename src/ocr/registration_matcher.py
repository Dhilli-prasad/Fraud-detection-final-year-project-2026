"""Compare independently extracted registration text without making fraud claims."""

from __future__ import annotations

from typing import Any

from src.ocr.registration_normalizer import normalize_registration
from src.ocr.registration_reader import RegistrationReader
from src.ocr.registration_validator import validate_indian_registration


class RegistrationConsistencyService:
    """Compare entered, before-image, and after-image plate observations."""

    def __init__(self, reader: RegistrationReader, *, minimum_confidence: float = 0.55) -> None:
        if not 0 <= minimum_confidence <= 1:
            raise ValueError("minimum_confidence must be in [0, 1]")
        self.reader = reader
        self.minimum_confidence = minimum_confidence

    def assess(
        self,
        claim_id: str,
        entered_registration: str | None,
        before_image: Any | None,
        after_image: Any | None,
        *,
        before_filename: str | None = None,
        after_filename: str | None = None,
        before_manual_crop: Any | None = None,
        after_manual_crop: Any | None = None,
    ) -> dict[str, Any]:
        if not isinstance(claim_id, str) or not claim_id.strip():
            return self._result("insufficient_information", "A claim ID is required for association.")
        entered = self._entered(entered_registration)
        if before_image is None and after_image is None and before_manual_crop is None and after_manual_crop is None and entered is None:
            return self._result("insufficient_information", "Provide an entered registration or at least one image/crop.")
        before = self.reader.read(before_image, filename=before_filename, manual_crop=before_manual_crop) if before_image is not None or before_manual_crop is not None else None
        after = self.reader.read(after_image, filename=after_filename, manual_crop=after_manual_crop) if after_image is not None or after_manual_crop is not None else None
        statuses = [item.get("status") for item in (before, after) if item is not None]
        if "multiple_plates_detected" in statuses:
            return self._result("multiple_plates_detected", "Multiple plate candidates need manual selection.", entered, before, after)
        if "model_unavailable" in statuses:
            return self._result("model_unavailable", "One or more required local plate/OCR models are unavailable.", entered, before, after)
        if any(status in {"low_confidence", "unreadable"} for status in statuses):
            return self._result("low_confidence", "One or more OCR results need manual confirmation.", entered, before, after)
        if any(item is not None and item.get("manual_confirmation_required") for item in (before, after)):
            return self._result("low_confidence", "OCR output contains ambiguity or unsupported format and needs manual confirmation.", entered, before, after)
        if statuses and all(status == "plate_not_visible" for status in statuses):
            return self._result("plate_not_visible", "No registration text or visible plate was available.", entered, before, after)
        checked: list[str] = []
        if before is None and after is None:
            return self._result("insufficient_information", "At least one image or manual crop is needed to compare registration observations.", entered)
        if entered and entered["normalized"]:
            checked.append(entered["normalized"])
        for observation in (before, after):
            if observation and observation.get("normalized"):
                if observation.get("confidence", 0) < self.minimum_confidence:
                    return self._result("low_confidence", "OCR confidence is below the configured review threshold.", entered, before, after)
                checked.append(observation["normalized"])
        if not checked:
            return self._result("plate_not_visible", "No readable registration was available.", entered, before, after)
        format_results = [validate_indian_registration(value) for value in checked]
        if any(item["status"] != "supported_format" for item in format_results):
            return self._result("unsupported_format", "One or more values do not match configured Indian formats.", entered, before, after)
        if any(value != checked[0] for value in checked[1:]):
            return self._result("potential_mismatch", "Registration observations differ and require human review.", entered, before, after)
        return self._result("consistent", "Available normalized registration observations match; vehicle identity is not verified.", entered, before, after)

    @staticmethod
    def _entered(value: str | None) -> dict[str, Any] | None:
        if value is None:
            return None
        normalized = normalize_registration(value)
        return {**normalized, "format_validation": validate_indian_registration(normalized["normalized"]), "source": "manual_entry"}

    @staticmethod
    def _result(status: str, message: str, entered: dict[str, Any] | None = None, before: dict[str, Any] | None = None, after: dict[str, Any] | None = None) -> dict[str, Any]:
        return {
            "status": status,
            "entered_registration": entered,
            "before_image_registration": before,
            "after_image_registration": after,
            "ocr_confidence": {"before": before.get("confidence") if before else None, "after": after.get("confidence") if after else None},
            "manual_confirmation_required": status != "consistent",
            "message": message,
            "fraud_conclusion": None,
            "limitations": ["Registration consistency is not proof of vehicle identity, ownership, claim causation, or fraud."],
        }
