"""Reproducible local case selection and contribution analysis."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap

from src.decision.prediction_service import ClaimPredictionService
from src.explainability.calibrated_explainer import explain_calibrated_probability
from src.explainability.explanation_service import ClaimExplanationService
from src.explainability.feature_mapping import rank_mean_absolute_contributions


_GROUP_LABELS = {
    "true_positive": (1, 1),
    "false_positive": (0, 1),
    "true_negative": (0, 0),
    "false_negative": (1, 0),
}


def choose_local_cases(
    labels: pd.Series,
    probabilities: np.ndarray,
    threshold: float,
    complete_mask: np.ndarray | None = None,
) -> dict[str, int]:
    """Choose one deterministic median-score claim per error group and one near cutoff."""
    y = np.asarray(labels, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    if y.shape != p.shape or y.ndim != 1:
        raise ValueError("Labels and probabilities must be aligned vectors.")
    complete = (
        np.ones(len(y), dtype=bool)
        if complete_mask is None
        else np.asarray(complete_mask, dtype=bool)
    )
    if complete.shape != y.shape or not complete.any():
        raise ValueError("Complete-record mask must align with the evaluation rows.")
    predicted = (p >= threshold).astype(int)
    selected: dict[str, int] = {}
    for name, (actual, predicted_value) in _GROUP_LABELS.items():
        candidates = np.flatnonzero(
            (y == actual) & (predicted == predicted_value) & complete
        )
        if not len(candidates):
            raise ValueError(f"No development-evaluation example exists for {name}.")
        ordered = candidates[np.argsort(p[candidates], kind="stable")]
        selected[name] = int(ordered[len(ordered) // 2])
    selected["near_threshold"] = int(
        np.argmin(np.where(complete, np.abs(p - threshold), np.inf))
    )
    return selected


def sample_error_groups(
    labels: pd.Series,
    probabilities: np.ndarray,
    threshold: float,
    per_group: int,
    seed: int,
) -> dict[str, np.ndarray]:
    """Draw reproducible group samples from the unchanged development-evaluation rows."""
    if per_group < 1:
        raise ValueError("Error-analysis sample size must be positive.")
    y = np.asarray(labels, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    predicted = (p >= threshold).astype(int)
    rng = np.random.default_rng(seed)
    samples: dict[str, np.ndarray] = {}
    for group_index, (name, (actual, predicted_value)) in enumerate(_GROUP_LABELS.items()):
        candidates = np.flatnonzero((y == actual) & (predicted == predicted_value))
        if len(candidates) == 0:
            samples[name] = np.array([], dtype=int)
            continue
        count = min(per_group, len(candidates))
        samples[name] = np.sort(
            rng.choice(candidates, size=count, replace=False)
        ).astype(int)
    return samples


def build_error_analysis_table(
    group_positions: Mapping[str, np.ndarray],
    all_positions: Sequence[int],
    contribution_values: pd.DataFrame,
    seed: int,
    bootstrap_replicates: int = 1000,
) -> pd.DataFrame:
    """Summarize signed and absolute contributions with bootstrap intervals."""
    if bootstrap_replicates < 100:
        raise ValueError("At least 100 bootstrap replicates are required.")
    position_to_row = {int(position): row for row, position in enumerate(all_positions)}
    rows: list[dict[str, Any]] = []
    for group_index, (group, positions) in enumerate(group_positions.items()):
        if not len(positions):
            continue
        row_indexes = [position_to_row[int(position)] for position in positions]
        sample = contribution_values.iloc[row_indexes]
        rng = np.random.default_rng(seed + group_index)
        bootstrap_indexes = rng.integers(
            0, len(sample), size=(bootstrap_replicates, len(sample))
        )
        for feature in contribution_values.columns:
            values = sample[feature].to_numpy(dtype=float)
            signed_means = values[bootstrap_indexes].mean(axis=1)
            absolute_means = np.abs(values[bootstrap_indexes]).mean(axis=1)
            rows.append(
                {
                    "prediction_group": group,
                    "feature": feature,
                    "sample_size": int(len(values)),
                    "mean_signed_contribution": float(values.mean()),
                    "mean_absolute_contribution": float(np.abs(values).mean()),
                    "signed_95_ci_lower": float(np.quantile(signed_means, 0.025)),
                    "signed_95_ci_upper": float(np.quantile(signed_means, 0.975)),
                    "absolute_95_ci_lower": float(np.quantile(absolute_means, 0.025)),
                    "absolute_95_ci_upper": float(np.quantile(absolute_means, 0.975)),
                }
            )
    return pd.DataFrame(rows).sort_values(
        ["prediction_group", "mean_absolute_contribution"],
        ascending=[True, False],
    )


def build_sensitive_feature_table(
    raw_features: pd.DataFrame,
    contributions: pd.DataFrame,
) -> pd.DataFrame:
    """Describe sampled contribution patterns for demographic and geographic fields."""
    sensitive_features = (
        "Age",
        "AgeOfPolicyHolder",
        "Sex",
        "MaritalStatus",
        "AccidentArea",
    )
    rows: list[dict[str, Any]] = []
    for feature in sensitive_features:
        if feature not in raw_features or feature not in contributions:
            continue
        values = raw_features[feature].reset_index(drop=True)
        effects = contributions[feature].reset_index(drop=True)
        if feature == "Age":
            groups = {"all_observed_sample": np.arange(len(values))}
        else:
            labels = values.astype("string").fillna("__MISSING__")
            groups = {
                str(level): np.flatnonzero(labels.to_numpy() == level)
                for level in sorted(labels.unique().tolist())
            }
        for category, positions in groups.items():
            subset = effects.iloc[positions].to_numpy(dtype=float)
            if not len(subset):
                continue
            row: dict[str, Any] = {
                "feature": feature,
                "category_or_scope": category,
                "sample_size": int(len(subset)),
                "mean_signed_contribution": float(subset.mean()),
                "median_signed_contribution": float(np.median(subset)),
                "mean_absolute_contribution": float(np.abs(subset).mean()),
            }
            if feature == "Age":
                numeric = pd.to_numeric(values.iloc[positions], errors="coerce")
                row["mean_input_value"] = float(numeric.mean())
            else:
                row["mean_input_value"] = None
            rows.append(row)
    return pd.DataFrame(rows)


def explain_local_cases(
    case_positions: Mapping[str, int],
    validation_features: pd.DataFrame,
    validation_labels: pd.Series,
    prediction_service: ClaimPredictionService,
    explanation_service: ClaimExplanationService,
    plots_dir: str,
) -> list[dict[str, Any]]:
    """Save actual development cases, contribution tables, and local plots."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results: list[dict[str, Any]] = []
    plot_directory = Path(plots_dir)
    for case_type, position in case_positions.items():
        row = validation_features.iloc[[position]]
        response = explanation_service.explain(row.iloc[0].to_dict())
        response["case_type"] = case_type
        response["source_validation_row_ordinal"] = int(position)
        response["actual_historical_label"] = int(validation_labels.iloc[position])
        if response["status"] != "ok":
            raise RuntimeError(
                f"Local explanation for {case_type} failed validation: "
                f"{response.get('reconstruction_residual')}"
            )

        values = np.asarray(
            [item["contribution"] for item in response["feature_contributions"]],
            dtype=float,
        )
        data = np.asarray(
            [item["feature_value"] for item in response["feature_contributions"]],
            dtype=object,
        )
        names = [item["feature"] for item in response["feature_contributions"]]
        explanation = shap.Explanation(
            values=values,
            base_values=response["base_value"],
            data=data,
            feature_names=names,
        )
        figure_path = plot_directory / f"local_{case_type}_waterfall.png"
        shap.plots.waterfall(explanation, max_display=15, show=False)
        figure = plt.gcf()
        figure.suptitle(
            f"{case_type.replace('_', ' ').title()} — calibrated probability",
            y=1.02,
        )
        figure.tight_layout()
        figure.savefig(figure_path, dpi=160, bbox_inches="tight")
        plt.close(figure)
        response["waterfall_plot"] = str(figure_path)

        try:
            force_path = plot_directory / f"local_{case_type}_force.png"
            shap.force_plot(
                response["base_value"],
                values,
                features=data,
                feature_names=names,
                matplotlib=True,
                show=False,
            )
            figure = plt.gcf()
            figure.savefig(force_path, dpi=160, bbox_inches="tight")
            plt.close(figure)
            response["force_plot"] = str(force_path)
        except (AttributeError, IndexError, TypeError, ValueError) as error:
            response["force_plot"] = None
            response["force_plot_note"] = (
                f"Force plot was unavailable for this mixed-type instance: {error}"
            )
        response["explanation_text"] = response.get("explanation_text", {})
        results.append(response)
    return results


def rank_error_patterns(error_table: pd.DataFrame, group: str) -> pd.DataFrame:
    """Return one ranked contribution summary for an error group."""
    selected = error_table.loc[error_table["prediction_group"] == group].copy()
    return selected.sort_values("mean_absolute_contribution", ascending=False)
