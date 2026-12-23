"""Explicitly report severity as unavailable without validated severity labels."""

from __future__ import annotations

from typing import Any, Sequence

from src.computer_vision.image_preprocessing import bounding_box_area_fraction


def assess_visible_damage_extent(
    detections: Sequence[dict[str, Any]],
    image_width: int,
    image_height: int,
) -> dict[str, Any]:
    """Return descriptive box measurements while refusing to invent severity."""
    observations: list[dict[str, Any]] = []
    for detection in detections:
        coordinates = detection.get("bbox_xyxy")
        if not isinstance(coordinates, (list, tuple)) or len(coordinates) != 4:
            raise ValueError("Each detection must contain four bbox_xyxy values.")
        area_fraction = bounding_box_area_fraction(
            tuple(float(value) for value in coordinates),
            image_width,
            image_height,
        )
        observations.append(
            {
                "class_name": str(detection.get("class_name", "unknown")),
                "visible_box_area_fraction": area_fraction,
                "confidence": float(detection.get("confidence", 0.0)),
            }
        )
    return {
        "status": "severity_unavailable",
        "severity": None,
        "severity_scale": None,
        "visible_damage_extent_observations": observations,
        "message": (
            "Bounding-box area is descriptive only. No validated Minor/Moderate/Severe "
            "labels or severity model are available."
        ),
    }
