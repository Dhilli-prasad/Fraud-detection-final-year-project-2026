"""Calibration and discrimination metrics with explicit bin accounting."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def expected_calibration_error(
    labels: Any,
    probabilities: Any,
    n_bins: int = 10,
) -> tuple[float, list[dict[str, Any]]]:
    """Calculate equal-width ECE and return every bin's count and averages."""
    y = np.asarray(labels, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    _validate_inputs(y, p)
    if n_bins < 1:
        raise ValueError("n_bins must be positive.")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.minimum(np.digitize(p, edges[1:-1], right=False), n_bins - 1)
    total = len(y)
    ece = 0.0
    details: list[dict[str, Any]] = []
    for index in range(n_bins):
        selected = bin_ids == index
        count = int(selected.sum())
        mean_probability = float(p[selected].mean()) if count else None
        observed_rate = float(y[selected].mean()) if count else None
        if count:
            ece += count / total * abs(mean_probability - observed_rate)
        details.append(
            {
                "bin": index,
                "lower_bound": float(edges[index]),
                "upper_bound": float(edges[index + 1]),
                "sample_count": count,
                "mean_predicted_probability": mean_probability,
                "observed_positive_rate": observed_rate,
            }
        )
    return float(ece), details


def calibration_intercept_slope(
    labels: Any,
    probabilities: Any,
) -> dict[str, float | None]:
    """Estimate logistic calibration intercept and slope, if optimization works."""
    y = np.asarray(labels, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    _validate_inputs(y, p)
    eps = np.finfo(float).eps
    logits = logit(np.clip(p, eps, 1.0 - eps))

    def objective(parameters: np.ndarray) -> tuple[float, np.ndarray]:
        linear = parameters[0] + parameters[1] * logits
        predicted = expit(linear)
        loss = -np.sum(
            y * np.log(np.clip(predicted, eps, 1.0))
            + (1 - y) * np.log(np.clip(1.0 - predicted, eps, 1.0))
        )
        residual = predicted - y
        gradient = np.array([residual.sum(), np.dot(residual, logits)])
        return float(loss), gradient

    result = minimize(
        objective,
        np.array([0.0, 1.0]),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 1000},
    )
    if not result.success or not np.isfinite(result.x).all():
        return {"intercept": None, "slope": None}
    return {
        "intercept": float(result.x[0]),
        "slope": float(result.x[1]),
    }


def evaluate_calibrated_probabilities(
    labels: Any,
    probabilities: Any,
    dummy_probability: float,
    threshold: float = 0.5,
    ece_bins: int = 10,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate probability quality and discrimination at a fixed threshold."""
    y = np.asarray(labels, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    _validate_inputs(y, p)
    if not 0.0 <= dummy_probability <= 1.0:
        raise ValueError("Dummy probability must be between zero and one.")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Threshold must be between zero and one.")
    prediction = p >= threshold
    brier = float(brier_score_loss(y, p, pos_label=1))
    dummy_brier = float(
        brier_score_loss(y, np.full(len(y), dummy_probability), pos_label=1)
    )
    ece, bins = expected_calibration_error(y, p, ece_bins)
    metrics = {
        "brier_score": brier,
        "brier_skill_score_vs_dummy": (
            float(1.0 - brier / dummy_brier) if dummy_brier > 0 else None
        ),
        "dummy_brier_score": dummy_brier,
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "expected_calibration_error": ece,
        "mean_predicted_probability": float(p.mean()),
        "observed_positive_prevalence": float(y.mean()),
        "average_precision": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "precision_at_0_5": float(precision_score(y, prediction, zero_division=0)),
        "recall_at_0_5": float(recall_score(y, prediction, zero_division=0)),
        "f1_at_0_5": float(f1_score(y, prediction, zero_division=0)),
        "predicted_positive_count_at_0_5": int(prediction.sum()),
        "calibration_intercept_slope": calibration_intercept_slope(y, p),
    }
    return metrics, bins


def _validate_inputs(labels: np.ndarray, probabilities: np.ndarray) -> None:
    if labels.ndim != 1 or probabilities.ndim != 1:
        raise ValueError("Labels and probabilities must be one-dimensional.")
    if len(labels) == 0 or len(labels) != len(probabilities):
        raise ValueError("Labels and probabilities must have equal non-zero length.")
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("Labels must contain both binary classes 0 and 1.")
    if not np.isfinite(probabilities).all():
        raise ValueError("Probabilities must be finite.")
    if ((probabilities < 0.0) | (probabilities > 1.0)).any():
        raise ValueError("Probabilities must lie between zero and one.")

