"""Descriptive comparison of explanation patterns across prediction outcomes."""

from __future__ import annotations

import pandas as pd


def compare_false_positive_patterns(error_table: pd.DataFrame) -> dict[str, object]:
    """Compare sampled false-positive and true-positive feature rankings."""
    ranked: dict[str, list[str]] = {}
    for group in ("true_positive", "false_positive", "true_negative", "false_negative"):
        selected = error_table.loc[error_table["prediction_group"] == group].sort_values(
            "mean_absolute_contribution", ascending=False
        )
        ranked[group] = selected["feature"].head(10).tolist()
    overlap = sorted(set(ranked["true_positive"]) & set(ranked["false_positive"]))
    return {
        "top_10_features_by_group": ranked,
        "shared_top_10_features_true_positive_false_positive": overlap,
        "interpretation": (
            "Shared rankings indicate that similar model-attribution patterns occur "
            "in both groups in these sampled records; they do not establish why a "
            "claim was classified incorrectly."
        ),
    }
