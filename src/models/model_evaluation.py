"""Validation-only probability extraction and binary classification metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def extract_positive_class_probabilities(
    estimator: Any,
    features: Any,
    positive_class: int = 1,
) -> np.ndarray:
    """Extract the probability column for the requested class label."""
    if not hasattr(estimator, "predict_proba"):
        raise TypeError("Estimator must implement predict_proba().")
    classifier = (
        estimator.named_steps["classifier"]
        if hasattr(estimator, "named_steps") and "classifier" in estimator.named_steps
        else estimator
    )
    classes = np.asarray(getattr(classifier, "classes_", []))
    matching_columns = np.flatnonzero(classes == positive_class)
    if matching_columns.size != 1:
        raise ValueError(
            f"Expected exactly one probability column for class {positive_class}; "
            f"found {matching_columns.size} in classes {classes.tolist()}."
        )

    probability_matrix = np.asarray(estimator.predict_proba(features), dtype=float)
    if probability_matrix.ndim != 2 or probability_matrix.shape[1] != len(classes):
        raise ValueError("predict_proba() returned an unexpected probability shape.")
    probabilities = probability_matrix[:, int(matching_columns[0])]
    if not np.isfinite(probabilities).all():
        raise ValueError("Positive-class probabilities contain non-finite values.")
    if ((probabilities < 0.0) | (probabilities > 1.0)).any():
        raise ValueError("Positive-class probabilities must be between zero and one.")
    return probabilities


def evaluate_validation_predictions(
    true_labels: Any,
    positive_probabilities: Any,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Calculate baseline metrics at the fixed threshold, without tuning it."""
    labels = np.asarray(true_labels)
    probabilities = np.asarray(positive_probabilities, dtype=float)
    if labels.ndim != 1 or probabilities.ndim != 1:
        raise ValueError("Labels and probabilities must be one-dimensional.")
    if len(labels) != len(probabilities) or len(labels) == 0:
        raise ValueError("Labels and probabilities must have the same non-zero length.")
    if set(np.unique(labels).tolist()) != {0, 1}:
        raise ValueError("Validation labels must contain both classes 0 and 1.")
    if not np.isfinite(probabilities).all():
        raise ValueError("Probabilities contain non-finite values.")
    if ((probabilities < 0.0) | (probabilities > 1.0)).any():
        raise ValueError("Probabilities must be between zero and one.")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Classification threshold must be between zero and one.")

    predicted_labels = (probabilities >= threshold).astype(int)
    predicted_positive_count = int(predicted_labels.sum())
    positive_support = int((labels == 1).sum())
    precision_defined = predicted_positive_count > 0
    notes: list[str] = []
    if not precision_defined:
        notes.append(
            "No positive claims were predicted at threshold 0.5; precision is "
            "mathematically undefined and is recorded as 0 with precision_defined=false."
        )

    matrix = confusion_matrix(labels, predicted_labels, labels=[0, 1])
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(labels, predicted_labels)),
        "balanced_accuracy": float(
            balanced_accuracy_score(labels, predicted_labels)
        ),
        "precision": float(
            precision_score(labels, predicted_labels, zero_division=0)
        ),
        "precision_defined": bool(precision_defined),
        "recall": float(recall_score(labels, predicted_labels, zero_division=0)),
        "f1": float(f1_score(labels, predicted_labels, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "average_precision": float(
            average_precision_score(labels, probabilities)
        ),
        "brier_score": float(brier_score_loss(labels, probabilities, pos_label=1)),
        "predicted_positive_count": predicted_positive_count,
        "positive_support": positive_support,
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_labels": ["genuine_0", "fraud_positive_1"],
        "notes": notes,
    }


def evaluate_estimator(
    estimator: Any,
    validation_features: Any,
    validation_labels: Any,
    threshold: float = 0.5,
) -> tuple[dict[str, Any], np.ndarray]:
    """Evaluate one fitted estimator on validation data only."""
    probabilities = extract_positive_class_probabilities(
        estimator, validation_features, positive_class=1
    )
    return (
        evaluate_validation_predictions(
            validation_labels, probabilities, threshold=threshold
        ),
        probabilities,
    )
