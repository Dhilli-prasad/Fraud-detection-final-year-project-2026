"""Map one-hot encoded explanations back to the original claim fields."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd


def map_transformed_features_to_original(
    transformed_names: Sequence[str],
    original_names: Sequence[str],
) -> list[str]:
    """Map numeric fields exactly and encoded fields by their original prefix."""
    originals = list(original_names)
    if len(originals) != len(set(originals)):
        raise ValueError("Original feature names must be unique.")

    mapping: list[str] = []
    for transformed in transformed_names:
        matches = [
            feature
            for feature in originals
            if transformed == feature or transformed.startswith(f"{feature}_")
        ]
        if not matches:
            raise ValueError(
                f"Transformed feature {transformed!r} has no original feature."
            )
        mapping.append(max(matches, key=len))
    return mapping


def aggregate_signed_contributions(
    values: np.ndarray,
    transformed_names: Sequence[str],
    original_names: Sequence[str],
) -> pd.DataFrame:
    """Sum encoded contributions per source field before ranking importance."""
    contributions = np.asarray(values, dtype=float)
    names = list(transformed_names)
    originals = list(original_names)
    if contributions.ndim != 2 or contributions.shape[1] != len(names):
        raise ValueError("SHAP values must align with the transformed feature schema.")
    mapping = map_transformed_features_to_original(names, originals)
    grouped = np.zeros((contributions.shape[0], len(originals)), dtype=float)
    original_positions = {name: index for index, name in enumerate(originals)}
    for encoded_index, original_name in enumerate(mapping):
        grouped[:, original_positions[original_name]] += contributions[:, encoded_index]
    return pd.DataFrame(grouped, columns=originals)


def rank_mean_absolute_contributions(values: pd.DataFrame) -> pd.DataFrame:
    """Rank source features by mean absolute signed contribution."""
    if values.empty:
        raise ValueError("Cannot rank an empty contribution table.")
    return (
        pd.DataFrame(
            {
                "feature": values.columns,
                "mean_absolute_contribution": values.abs().mean(axis=0).to_numpy(),
                "mean_signed_contribution": values.mean(axis=0).to_numpy(),
            }
        )
        .sort_values("mean_absolute_contribution", ascending=False)
        .reset_index(drop=True)
    )
