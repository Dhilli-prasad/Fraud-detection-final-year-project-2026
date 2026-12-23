"""Data-derived, optional risk-band validation for research predictions."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _wilson_interval(successes: int, count: int, z: float = 1.96) -> tuple[float, float]:
    if count == 0:
        return (0.0, 1.0)
    rate = successes / count
    denominator = 1.0 + z * z / count
    center = (rate + z * z / (2 * count)) / denominator
    margin = z * np.sqrt(rate * (1 - rate) / count + z * z / (4 * count * count))
    return float(max(0.0, center - margin / denominator)), float(
        min(1.0, center + margin / denominator)
    )


def validate_risk_tiers(
    labels: Any,
    probabilities: Any,
    medium_boundary: float,
    high_boundary: float,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Support Low/Medium/High only if ordered bands are populated and monotonic."""
    y = np.asarray(labels, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    if y.ndim != 1 or p.ndim != 1 or len(y) == 0 or len(y) != len(p):
        raise ValueError("Labels and probabilities must be equal, non-empty vectors.")
    if not (0.0 <= medium_boundary < high_boundary <= 1.0):
        raise ValueError("Risk boundaries must satisfy 0 <= medium < high <= 1.")
    categories = np.where(
        p >= high_boundary,
        "High risk",
        np.where(p >= medium_boundary, "Medium risk", "Low risk"),
    )
    rows = []
    for category in ("Low risk", "Medium risk", "High risk"):
        selected = categories == category
        count = int(selected.sum())
        positive_count = int(y[selected].sum())
        lower, upper = _wilson_interval(positive_count, count)
        rows.append(
            {
                "risk_category": category,
                "claim_count": count,
                "observed_positive_count": positive_count,
                "observed_positive_rate": (
                    float(positive_count / count) if count else None
                ),
                "wilson_95_lower": lower if count else None,
                "wilson_95_upper": upper if count else None,
                "coverage_percent": float(100.0 * count / len(y)),
            }
        )
    table = pd.DataFrame(rows)
    rates = table["observed_positive_rate"].tolist()
    supported = all(count > 0 for count in table["claim_count"]) and (
        rates[0] < rates[1] < rates[2]
    )
    return (
        {
            "supported": bool(supported),
            "medium_boundary": float(medium_boundary),
            "high_boundary": float(high_boundary),
            "boundary_sources": {
                "medium": "selection-subset 10% investigation-budget threshold",
                "high": "selection-subset threshold targeting at least 20% precision",
            },
            "reason": (
                "Observed positive-label rates are ordered across all three populated "
                "bands."
                if supported
                else "Three ordered, populated bands were not supported; use continuous "
                "probabilities and a binary review recommendation instead."
            ),
        },
        table,
    )

