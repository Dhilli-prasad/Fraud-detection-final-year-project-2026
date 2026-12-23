"""Global SHAP summaries using original claim-feature names."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.explainability.feature_mapping import rank_mean_absolute_contributions


_PROBABILITY_XLABEL = (
    "SHAP contribution to calibrated FraudFound=1 probability (0-1 units)"
)


def build_global_importance(
    calibrated_values: pd.DataFrame,
    tree_values: pd.DataFrame,
) -> pd.DataFrame:
    """Combine probability-space rankings with separately labelled raw-margin values."""
    calibrated = rank_mean_absolute_contributions(calibrated_values).rename(
        columns={
            "mean_absolute_contribution": "calibrated_mean_absolute_contribution",
            "mean_signed_contribution": "calibrated_mean_signed_contribution",
        }
    )
    tree = rank_mean_absolute_contributions(tree_values).rename(
        columns={
            "mean_absolute_contribution": "raw_margin_mean_absolute_contribution",
            "mean_signed_contribution": "raw_margin_mean_signed_contribution",
        }
    )
    result = calibrated.merge(tree, on="feature", how="outer")
    return result.sort_values(
        "calibrated_mean_absolute_contribution", ascending=False
    ).reset_index(drop=True)


def save_global_explanation_plots(
    calibrated_values: pd.DataFrame,
    base_values: np.ndarray,
    raw_features: pd.DataFrame,
    categorical_features: Sequence[str],
    importance: pd.DataFrame,
    plots_dir: str | Path,
) -> list[str]:
    """Save beeswarm, importance, dependence, and contribution distribution plots."""
    destination = Path(plots_dir)
    destination.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    explanation = shap.Explanation(
        values=calibrated_values.to_numpy(dtype=float),
        base_values=np.asarray(base_values, dtype=float),
        feature_names=list(calibrated_values.columns),
    )
    beeswarm_path = destination / "global_shap_beeswarm.png"
    shap.plots.beeswarm(
        explanation,
        max_display=min(20, len(calibrated_values.columns)),
        color=None,
        show=False,
    )
    figure = plt.gcf()
    figure.suptitle(
        "Calibrated probability SHAP contributions (original features)",
        y=1.02,
    )
    figure.tight_layout()
    figure.savefig(beeswarm_path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    saved.append(str(beeswarm_path))

    top = importance.head(min(20, len(importance))).sort_values(
        "calibrated_mean_absolute_contribution"
    )
    figure, axis = plt.subplots(figsize=(9, max(5, 0.32 * len(top))))
    axis.barh(
        top["feature"],
        top["calibrated_mean_absolute_contribution"],
        color="#3478a8",
    )
    axis.set_xlabel("Mean absolute calibrated probability contribution")
    axis.set_title("Global feature importance (calibrated probability SHAP)")
    figure.tight_layout()
    path = destination / "mean_absolute_shap_importance.png"
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    saved.append(str(path))

    for feature in importance["feature"].head(min(8, len(importance))):
        figure, axis = plt.subplots(figsize=(8, 4.5))
        contributions = calibrated_values[feature].to_numpy(dtype=float)
        values = raw_features[feature]
        if feature in categorical_features:
            categories = values.astype("string").fillna("__MISSING__")
            ordered = categories.value_counts().index.tolist()
            x_positions = {value: index for index, value in enumerate(ordered)}
            x = categories.map(x_positions).to_numpy(dtype=float)
            jitter = np.random.default_rng(42).uniform(-0.12, 0.12, len(x))
            axis.scatter(x + jitter, contributions, alpha=0.65, s=22)
            axis.set_xticks(range(len(ordered)), ordered, rotation=35, ha="right")
            axis.set_xlabel(f"{feature} category (categorical levels; not a numeric scale)")
        else:
            numeric_values = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
            axis.scatter(numeric_values, contributions, alpha=0.65, s=22)
            axis.set_xlabel(feature)
        axis.axhline(0.0, color="black", linewidth=0.8, alpha=0.6)
        axis.set_ylabel(_PROBABILITY_XLABEL)
        axis.set_title(f"SHAP dependence: {feature}")
        figure.tight_layout()
        path = destination / f"dependence_{_slug(feature)}.png"
        figure.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(figure)
        saved.append(str(path))

    distribution_features = importance["feature"].head(min(10, len(importance))).tolist()
    figure, axis = plt.subplots(figsize=(10, max(5, 0.42 * len(distribution_features))))
    axis.boxplot(
        [calibrated_values[feature].to_numpy(dtype=float) for feature in distribution_features],
        vert=False,
        showfliers=False,
    )
    axis.set_yticks(range(1, len(distribution_features) + 1), distribution_features)
    axis.axvline(0.0, color="black", linewidth=0.8, alpha=0.6)
    axis.set_xlabel(_PROBABILITY_XLABEL)
    axis.set_title("Contribution distributions for the ten most important features")
    figure.tight_layout()
    path = destination / "feature_contribution_distributions.png"
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    saved.append(str(path))
    return saved


def _slug(value: str) -> str:
    return "".join(character.lower() if character.isalnum() else "_" for character in value).strip("_")
