"""Leakage-aware calibration helpers for already-fitted model pipelines."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.model_selection import train_test_split


def create_development_subsets(
    labels: pd.Series,
    random_seed: int,
) -> dict[str, np.ndarray]:
    """Split validation row positions into stratified 40/30/30 subsets."""
    y = np.asarray(labels, dtype=int)
    if y.ndim != 1 or len(y) < 3 or set(np.unique(y)) != {0, 1}:
        raise ValueError("Subset labels must contain both classes in a 1-D array.")
    all_positions = np.arange(len(y))
    calibration, remaining = train_test_split(
        all_positions,
        test_size=0.6,
        random_state=random_seed,
        stratify=y,
    )
    selection, development_evaluation = train_test_split(
        remaining,
        test_size=0.5,
        random_state=random_seed,
        stratify=y[remaining],
    )
    subsets = {
        "calibration_fit": np.sort(calibration),
        "selection": np.sort(selection),
        "development_evaluation": np.sort(development_evaluation),
    }
    joined = np.concatenate(list(subsets.values()))
    if len(joined) != len(y) or len(np.unique(joined)) != len(y):
        raise RuntimeError("Development subsets overlap or omit validation rows.")
    for name, positions in subsets.items():
        if set(np.unique(y[positions])) != {0, 1}:
            raise ValueError(f"{name} does not contain both target classes.")
    return subsets


def fit_frozen_calibrator(
    fitted_pipeline: Any,
    calibration_features: pd.DataFrame,
    calibration_labels: pd.Series,
    method: str,
) -> CalibratedClassifierCV:
    """Fit only a sigmoid or isotonic mapping around an unchanged fitted model."""
    if method not in {"sigmoid", "isotonic"}:
        raise ValueError("Calibration method must be 'sigmoid' or 'isotonic'.")
    y = np.asarray(calibration_labels, dtype=int)
    if len(y) != len(calibration_features) or set(np.unique(y)) != {0, 1}:
        raise ValueError("Calibration data must align and contain both classes.")
    before = np.asarray(fitted_pipeline.predict_proba(calibration_features))
    calibrator = CalibratedClassifierCV(
        estimator=FrozenEstimator(fitted_pipeline),
        method=method,
        ensemble="auto",
    )
    calibrator.fit(calibration_features, y)
    after = np.asarray(fitted_pipeline.predict_proba(calibration_features))
    if before.shape != after.shape or not np.allclose(
        before, after, rtol=0.0, atol=1e-12
    ):
        raise RuntimeError("Fitting the calibrator changed the frozen base model.")
    return calibrator

