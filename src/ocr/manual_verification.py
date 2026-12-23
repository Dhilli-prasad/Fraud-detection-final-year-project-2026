"""Explicit human review actions; these are not reported as automated OCR."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from src.ocr.registration_normalizer import normalize_registration
from src.ocr.registration_validator import validate_indian_registration


class ManualRegistrationVerification:
    """Record a reviewer-confirmed candidate or correction with provenance."""

    @staticmethod
    def verify(
        *,
        entered_text: str,
        corrected_text: str | None = None,
        verification_source: str,
        ocr_result: dict[str, Any] | None = None,
        image_fingerprint: str | None = None,
    ) -> dict[str, Any]:
        if not verification_source.strip():
            raise ValueError("verification_source is required")
        original = normalize_registration(entered_text)
        corrected = normalize_registration(corrected_text) if corrected_text is not None else None
        accepted = corrected or original
        format_validation = validate_indian_registration(accepted["normalized"])
        needs_review = format_validation["status"] != "supported_format"
        return {
            "status": "manual_confirmation_required" if needs_review else "manually_verified",
            "automated_ocr_succeeded": bool(ocr_result and ocr_result.get("status") == "ok"),
            "original_raw_text": entered_text,
            "original_normalized_text": original["normalized"],
            "corrected_raw_text": corrected_text,
            "corrected_normalized_text": corrected["normalized"] if corrected else None,
            "selected_registration": accepted["normalized"],
            "format_validation": format_validation,
            "verification_source": verification_source.strip(),
            "ocr_model_version": (ocr_result or {}).get("model_version"),
            "ocr_confidence": (ocr_result or {}).get("confidence"),
            "image_fingerprint_sha256": image_fingerprint,
            "verified_at_utc": datetime.now(timezone.utc).isoformat(),
            "requires_human_review": needs_review,
        }

    @staticmethod
    def confirm_candidate(
        candidate: str,
        ocr_result: dict[str, Any],
        *,
        verification_source: str,
        image_fingerprint: str | None = None,
    ) -> dict[str, Any]:
        allowed = {ocr_result.get("normalized", "")}
        allowed.update(item.get("value", "") for item in ocr_result.get("alternatives", []))
        normalized_candidate = normalize_registration(candidate)["normalized"]
        if normalized_candidate not in allowed:
            raise ValueError("Candidate was not present in the OCR output or generated ambiguity alternatives")
        return ManualRegistrationVerification.verify(
            entered_text=ocr_result.get("raw_text", ""),
            corrected_text=candidate,
            verification_source=verification_source,
            ocr_result=ocr_result,
            image_fingerprint=image_fingerprint,
        )
