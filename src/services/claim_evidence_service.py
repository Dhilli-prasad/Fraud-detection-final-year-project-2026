"""Opt-in private JSON evidence records with hashed claim directories."""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class ClaimEvidenceService:
    """Store minimal OCR evidence locally; caller must opt in and protect the root."""

    def __init__(self, root: str | Path, *, enabled: bool = False) -> None:
        self.root = Path(root).expanduser().resolve()
        self.enabled = enabled

    def record_registration(
        self,
        claim_id: str,
        *,
        image_references: dict[str, str | None],
        image_fingerprints: dict[str, str | None],
        registration_result: dict[str, Any],
        manual_corrections: list[dict[str, Any]] | None = None,
    ) -> Path:
        """Write one claim-scoped JSON record without raw claim ID or image bytes."""
        if not self.enabled:
            raise PermissionError("Private OCR evidence storage is disabled; enable it explicitly.")
        if not isinstance(claim_id, str) or not claim_id.strip():
            raise ValueError("claim_id is required")
        claim_hash = hashlib.sha256(claim_id.encode("utf-8")).hexdigest()
        directory = self.root / claim_hash[:2] / claim_hash
        directory.mkdir(parents=True, exist_ok=True)
        resolved_directory = directory.resolve()
        if not resolved_directory.is_relative_to(self.root):
            raise ValueError("Evidence destination escaped configured root")
        record = {
            "claim_id_sha256": claim_hash,
            "image_references": image_references,
            "image_fingerprints_sha256": image_fingerprints,
            "entered_registration": registration_result.get("entered_registration"),
            "before_image_registration": registration_result.get("before_image_registration"),
            "after_image_registration": registration_result.get("after_image_registration"),
            "verification_status": registration_result.get("status"),
            "model_versions": {
                "before_detector": (registration_result.get("before_image_registration") or {}).get("detector_model_version"),
                "before_ocr": (registration_result.get("before_image_registration") or {}).get("ocr_model_version"),
                "after_detector": (registration_result.get("after_image_registration") or {}).get("detector_model_version"),
                "after_ocr": (registration_result.get("after_image_registration") or {}).get("ocr_model_version"),
            },
            "manual_corrections": manual_corrections or [],
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        path = directory / f"registration_{uuid.uuid4().hex}.json"
        with path.open("x", encoding="utf-8") as handle:
            json.dump(record, handle, indent=2, ensure_ascii=False, allow_nan=False)
        return path
