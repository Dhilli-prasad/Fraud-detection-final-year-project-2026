"""Combine visual observations for one claim without changing tabular risk scores."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.computer_vision.damage_comparator import VehicleDamageComparator
from src.computer_vision.image_validator import (
    EvidenceStore,
    validate_image,
)
from src.ocr.registration_matcher import RegistrationConsistencyService


class VisualClaimAssessmentService:
    """Orchestrate optional evidence retention and visual-only comparison."""

    def __init__(
        self,
        comparator: VehicleDamageComparator,
        evidence_store: EvidenceStore | None = None,
        *,
        store_source_evidence: bool = False,
        registration_service: RegistrationConsistencyService | None = None,
    ) -> None:
        if store_source_evidence and evidence_store is None:
            raise ValueError("An EvidenceStore is required when source storage is enabled.")
        self.comparator = comparator
        self.evidence_store = evidence_store
        self.store_source_evidence = store_source_evidence
        self.registration_service = registration_service

    def assess(
        self,
        claim_id: str,
        before_image: str | Path | bytes,
        after_image: str | Path | bytes,
        *,
        before_filename: str | None = None,
        after_filename: str | None = None,
        entered_registration: str | None = None,
        before_manual_plate_crop: Any | None = None,
        after_manual_plate_crop: Any | None = None,
    ) -> dict[str, Any]:
        """Return visual observations and keep evidence storage opt-in."""
        if not isinstance(claim_id, str) or not claim_id.strip():
            raise ValueError("claim_id must not be empty.")
        if self.store_source_evidence:
            validate_image(before_image, filename=before_filename)
            validate_image(after_image, filename=after_filename)
        evidence_references: list[str] = []
        if self.store_source_evidence and self.evidence_store is not None:
            evidence_references.append(
                str(
                    self.evidence_store.store_source(
                        claim_id,
                        before_image,
                        "before",
                        filename=before_filename,
                    )
                )
            )
            evidence_references.append(
                str(
                    self.evidence_store.store_source(
                        claim_id,
                        after_image,
                        "after",
                        filename=after_filename,
                    )
                )
            )
        comparison = self.comparator.compare(
            before_image,
            after_image,
            before_filename=before_filename,
            after_filename=after_filename,
            claim_id=claim_id,
        )
        if self.registration_service is None:
            registration_consistency = {
                "status": "insufficient_information",
                "message": "Registration reader is not configured.",
                "entered_registration": None,
                "before_image_registration": None,
                "after_image_registration": None,
                "ocr_confidence": {"before": None, "after": None},
                "manual_confirmation_required": True,
                "fraud_conclusion": None,
            }
        else:
            registration_consistency = self.registration_service.assess(
                claim_id,
                entered_registration,
                before_image,
                after_image,
                before_filename=before_filename,
                after_filename=after_filename,
                before_manual_crop=before_manual_plate_crop,
                after_manual_crop=after_manual_plate_crop,
            )
        manual_review_reasons = [
            "Visual observations require human review and do not establish fraud."
        ]
        if comparison["status"] in {
            "comparison_inconclusive",
            "model_unavailable",
            "invalid_image",
            "corrupted_image",
        }:
            manual_review_reasons.append("The image model or comparison was unavailable or inconclusive.")
        registration_status = registration_consistency.get("status")
        if registration_status != "consistent":
            manual_review_reasons.append(
                f"Registration review status: {registration_status or 'unavailable'}."
            )
        before_damage = comparison.get("before_detection")
        after_damage = comparison.get("after_detection")
        image_quality_warnings = {
            "before": ((before_damage or {}).get("image_quality") or {}).get("warnings", []),
            "after": ((after_damage or {}).get("image_quality") or {}).get("warnings", []),
        }
        model_versions = {
            "damage_before": (before_damage or {}).get("model_version"),
            "damage_after": (after_damage or {}).get("model_version"),
            "registration_before_detector": ((registration_consistency.get("before_image_registration") or {}).get("detector_model_version")),
            "registration_before_ocr": ((registration_consistency.get("before_image_registration") or {}).get("ocr_model_version")),
            "registration_after_detector": ((registration_consistency.get("after_image_registration") or {}).get("detector_model_version")),
            "registration_after_ocr": ((registration_consistency.get("after_image_registration") or {}).get("ocr_model_version")),
        }
        return {
            "claim_id": claim_id,
            "status": comparison["status"],
            "visual_observations": comparison,
            "before_image_damage": before_damage,
            "after_image_damage": after_damage,
            "damage_comparison": comparison,
            "entered_registration": registration_consistency.get("entered_registration"),
            "before_image_registration": registration_consistency.get("before_image_registration"),
            "after_image_registration": registration_consistency.get("after_image_registration"),
            "registration_consistency": registration_consistency,
            "OCR_confidence": registration_consistency.get("ocr_confidence"),
            "image_quality_warnings": image_quality_warnings,
            "model_versions": model_versions,
            "severity": {
                "status": "severity_unavailable",
                "severity": None,
                "severity_scale": None,
            },
            "evidence_references": evidence_references,
            "requires_human_review": True,
            "manual_review_reasons": manual_review_reasons,
            "fraud_probability": None,
            "fraud_risk_category": None,
            "limitations": [
                "Vehicle-damage observations are separate from the calibrated tabular fraud model.",
                "Damage, image similarity, or a missing detection is not proof of fraud or its absence.",
                "The service does not verify vehicle identity, damage timing, or claim causation.",
            ],
        }
