"""Small, ground-truth-based OCR metrics; never runs inference or invents data."""

from __future__ import annotations

from typing import Iterable


def _edit_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for i, char_left in enumerate(left, 1):
        current = [i]
        for j, char_right in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (char_left != char_right)))
        previous = current
    return previous[-1]


def evaluate_ocr_pairs(pairs: Iterable[tuple[str, str | None]], latencies_seconds: Iterable[float] = ()) -> dict[str, float | int | None]:
    """Evaluate (ground truth, prediction) pairs; None means unreadable/missing."""
    rows = list(pairs)
    if not rows:
        raise ValueError("At least one labeled evaluation pair is required.")
    normalized = [(str(gt).strip().upper(), None if pred is None else str(pred).strip().upper()) for gt, pred in rows]
    if any(not truth for truth, _ in normalized):
        raise ValueError("Ground-truth registrations must be non-empty.")
    latencies = [float(value) for value in latencies_seconds]
    if any(value < 0 for value in latencies):
        raise ValueError("Latencies cannot be negative.")
    char_count = sum(len(gt) for gt, _ in normalized)
    edits = sum(len(gt) if pred is None else _edit_distance(gt, pred) for gt, pred in normalized)
    return {
        "sample_count": len(normalized),
        "exact_match_accuracy": sum(pred == gt for gt, pred in normalized) / len(normalized),
        "character_error_rate": edits / char_count,
        "unreadable_rate": sum(pred is None or not pred for _, pred in normalized) / len(normalized),
        "mean_latency_seconds": sum(latencies) / len(latencies) if latencies else None,
    }
