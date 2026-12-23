"""Validation helpers for SHAP output dimensions and reconstruction."""

from __future__ import annotations

from typing import Any

import numpy as np


def normalize_scalar_shap_output(
    values: Any,
    base_values: Any,
    row_count: int,
    feature_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize scalar-output SHAP arrays to (rows, features) and (rows,)."""
    shap_values = np.asarray(values, dtype=float)
    bases = np.asarray(base_values, dtype=float)
    if shap_values.ndim == 3 and shap_values.shape[-1] == 1:
        shap_values = shap_values[..., 0]
    if shap_values.shape != (row_count, feature_count):
        raise ValueError(
            "SHAP value dimensions do not match the requested rows and features: "
            f"{shap_values.shape} != {(row_count, feature_count)}."
        )
    if bases.ndim == 0:
        bases = np.full(row_count, float(bases), dtype=float)
    elif bases.ndim == 2 and bases.shape == (row_count, 1):
        bases = bases[:, 0]
    if bases.shape != (row_count,):
        raise ValueError(
            f"SHAP base values must have shape {(row_count,)}, got {bases.shape}."
        )
    if not np.isfinite(shap_values).all() or not np.isfinite(bases).all():
        raise ValueError("SHAP values and base values must be finite.")
    return shap_values, bases


def validate_reconstruction(
    base_values: Any,
    contributions: Any,
    model_outputs: Any,
    tolerance: float,
) -> dict[str, Any]:
    """Check that the reference output plus SHAP contributions reconstructs output."""
    bases = np.asarray(base_values, dtype=float)
    values = np.asarray(contributions, dtype=float)
    outputs = np.asarray(model_outputs, dtype=float)
    if values.ndim != 2:
        raise ValueError("Contributions must be a two-dimensional array.")
    if bases.ndim == 0:
        bases = np.full(values.shape[0], float(bases), dtype=float)
    if bases.shape != (values.shape[0],) or outputs.shape != (values.shape[0],):
        raise ValueError("Bases, contributions, and model outputs do not align.")
    if tolerance <= 0:
        raise ValueError("Reconstruction tolerance must be positive.")
    residuals = bases + values.sum(axis=1) - outputs
    maximum_residual = float(np.max(np.abs(residuals))) if len(residuals) else 0.0
    return {
        "passed": bool(maximum_residual <= tolerance),
        "tolerance": float(tolerance),
        "maximum_absolute_residual": maximum_residual,
        "mean_absolute_residual": (
            float(np.mean(np.abs(residuals))) if len(residuals) else 0.0
        ),
        "residuals": residuals.tolist(),
    }
