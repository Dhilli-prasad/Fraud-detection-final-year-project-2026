"""Compare visible model detections without asserting identity or damage timing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.computer_vision.damage_detector import VehicleDamageDetector
from src.computer_vision.image_alignment import AlignmentResult, estimate_alignment
from src.computer_vision.image_validator import ImageValidationError, validate_image
from src.computer_vision.severity_assessment import assess_visible_damage_extent


def _intersection_over_union(
    first: list[float],
    second: list[float],
) -> float:
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def _project_after_box(
    coordinates: list[float],
    homography: np.ndarray,
) -> list[float] | None:
    x1, y1, x2, y2 = coordinates
    corners = np.float32(
        [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
    ).reshape(-1, 1, 2)
    transformed = cv2.perspectiveTransform(corners, homography).reshape(-1, 2)
    if not np.isfinite(transformed).all():
        return None
    return [
        float(np.min(transformed[:, 0])),
        float(np.min(transformed[:, 1])),
        float(np.max(transformed[:, 0])),
        float(np.max(transformed[:, 1])),
    ]


def _alignment_payload(result: AlignmentResult) -> dict[str, Any]:
    return {
        "reliable": result.reliable,
        "method": result.method,
        "tentative_match_count": result.tentative_match_count,
        "inlier_count": result.inlier_count,
        "inlier_ratio": result.inlier_ratio,
        "median_reprojection_error": result.median_reprojection_error,
        "reason": result.reason,
    }


class VehicleDamageComparator:
    """Run before/after detections and report only visual, alignment-qualified findings."""

    def __init__(
        self,
        detector: VehicleDamageDetector,
        *,
        alignment_method: str = "ORB",
        minimum_box_iou: float = 0.1,
    ) -> None:
        if not 0.0 <= minimum_box_iou <= 1.0:
            raise ValueError("minimum_box_iou must be between zero and one.")
        self.detector = detector
        self.alignment_method = alignment_method
        self.minimum_box_iou = minimum_box_iou

    def compare(
        self,
        before_source: str | Path | bytes,
        after_source: str | Path | bytes,
        *,
        before_filename: str | None = None,
        after_filename: str | None = None,
        claim_id: str | None = None,
    ) -> dict[str, Any]:
        """Return inconclusive status for invalid input, unavailable models, or poor alignment."""
        try:
            before_image = validate_image(before_source, filename=before_filename)
            after_image = validate_image(after_source, filename=after_filename)
        except ImageValidationError as error:
            return self._inconclusive(error.status, str(error), None, None, None)

        before_result = self.detector.detect(
            before_source,
            filename=before_filename,
            claim_id=claim_id,
        )
        after_result = self.detector.detect(
            after_source,
            filename=after_filename,
            claim_id=claim_id,
        )
        if before_result["status"] != "ok" or after_result["status"] != "ok":
            return self._inconclusive(
                "comparison_inconclusive",
                "Both images need a verified damage model before they can be compared.",
                before_result,
                after_result,
                None,
            )

        alignment = estimate_alignment(
            before_image.rgb,
            after_image.rgb,
            method=self.alignment_method,
        )
        if not alignment.reliable or alignment.homography_after_to_before is None:
            return self._inconclusive(
                "comparison_inconclusive",
                alignment.reason or "The viewpoints could not be aligned reliably.",
                before_result,
                after_result,
                _alignment_payload(alignment),
            )

        before_detections = before_result["detections"]
        after_detections = after_result["detections"]
        matched_before: set[int] = set()
        matched_after: set[int] = set()
        findings: list[dict[str, Any]] = []
        for after_index, after_detection in enumerate(after_detections):
            projected = _project_after_box(
                after_detection["bbox_xyxy"],
                alignment.homography_after_to_before,
            )
            if projected is None:
                continue
            best_match: tuple[float, int] | None = None
            for before_index, before_detection in enumerate(before_detections):
                if before_detection["class_id"] != after_detection["class_id"]:
                    continue
                overlap = _intersection_over_union(
                    before_detection["bbox_xyxy"],
                    projected,
                )
                if best_match is None or overlap > best_match[0]:
                    best_match = (overlap, before_index)
            if best_match and best_match[0] >= self.minimum_box_iou:
                before_index = best_match[1]
                matched_before.add(before_index)
                matched_after.add(after_index)
                findings.append(
                    {
                        "observation": "damage_type_visible_in_both_images",
                        "class_name": after_detection["class_name"],
                        "before_box_xyxy": before_detections[before_index]["bbox_xyxy"],
                        "after_box_xyxy": after_detection["bbox_xyxy"],
                        "identity_verified": False,
                        "timing_established": False,
                    }
                )

        for index, detection in enumerate(after_detections):
            if index not in matched_after:
                findings.append(
                    {
                        "observation": "damage_type_visible_only_in_after_image",
                        "class_name": detection["class_name"],
                        "after_box_xyxy": detection["bbox_xyxy"],
                        "identity_verified": False,
                        "timing_established": False,
                    }
                )
        for index, detection in enumerate(before_detections):
            if index not in matched_before:
                findings.append(
                    {
                        "observation": "damage_type_visible_only_in_before_image",
                        "class_name": detection["class_name"],
                        "before_box_xyxy": detection["bbox_xyxy"],
                        "identity_verified": False,
                        "timing_established": False,
                    }
                )

        comparison_status = (
            "no_detections_in_either_image"
            if not before_detections and not after_detections
            else "visual_comparison_available_identity_unverified"
        )
        return {
            "status": comparison_status,
            "before_detection": before_result,
            "after_detection": after_result,
            "alignment": _alignment_payload(alignment),
            "findings": findings,
            "before_severity": assess_visible_damage_extent(
                before_detections,
                before_image.width,
                before_image.height,
            ),
            "after_severity": assess_visible_damage_extent(
                after_detections,
                after_image.width,
                after_image.height,
            ),
            "same_vehicle_identity_verified": False,
            "damage_timing_established": False,
            "limitations": [
                "Visual similarity and claim association do not prove that both images show the same vehicle.",
                "A damage observation visible only in one image may reflect viewpoint, lighting, occlusion, or model error.",
                "The comparison does not establish when damage occurred or whether it is related to a claim.",
                "No visual finding changes the separate tabular fraud-risk probability.",
            ],
        }

    @staticmethod
    def _inconclusive(
        status: str,
        reason: str,
        before_result: dict[str, Any] | None,
        after_result: dict[str, Any] | None,
        alignment: dict[str, Any] | None,
    ) -> dict[str, Any]:
        return {
            "status": status,
            "before_detection": before_result,
            "after_detection": after_result,
            "alignment": alignment,
            "findings": [],
            "before_severity": {
                "status": "severity_unavailable",
                "severity": None,
                "severity_scale": None,
            },
            "after_severity": {
                "status": "severity_unavailable",
                "severity": None,
                "severity_scale": None,
            },
            "same_vehicle_identity_verified": False,
            "damage_timing_established": False,
            "message": reason,
            "limitations": [
                "No reliable visual comparison was produced.",
                "No visual finding changes the separate tabular fraud-risk probability.",
            ],
        }
