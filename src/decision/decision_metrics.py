"""Binary decision metrics for a selected probability threshold."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import confusion_matrix, fbeta_score, precision_score, recall_score


def evaluate_threshold(labels: Any, probabilities: Any, threshold: float) -> dict[str, Any]:
    """Return confusion counts, operating metrics, and investigation workload."""
    y = np.asarray(labels, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    if y.ndim != 1 or p.ndim != 1 or len(y) == 0 or len(y) != len(p):
        raise ValueError("Labels and probabilities must be equal, non-empty vectors.")
    if set(np.unique(y)) != {0, 1} or not np.isfinite(p).all():
        raise ValueError("Require binary labels and finite probabilities.")
    if ((p < 0.0) | (p > 1.0)).any() or not 0.0 <= threshold <= 1.0:
        raise ValueError("Probabilities and threshold must be between zero and one.")

    predicted = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    precision_defined = int(tp + fp) > 0
    recall = float(recall_score(y, predicted, zero_division=0))
    specificity = float(tn / (tn + fp)) if tn + fp else 0.0
    precision = float(precision_score(y, predicted, zero_division=0))
    return {
        "threshold": float(threshold),
        "precision": precision,
        "precision_defined": precision_defined,
        "recall": recall,
        "f1": float(fbeta_score(y, predicted, beta=1, zero_division=0)),
        "f2": float(fbeta_score(y, predicted, beta=2, zero_division=0)),
        "specificity": specificity,
        "balanced_accuracy": float((recall + specificity) / 2.0),
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else 0.0,
        "false_negative_rate": float(fn / (fn + tp)) if fn + tp else 0.0,
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
        "claims_flagged": int(predicted.sum()),
        "claims_flagged_percent": float(100.0 * predicted.mean()),
        "false_positives_per_1000": float(1000.0 * fp / len(y)),
    }

