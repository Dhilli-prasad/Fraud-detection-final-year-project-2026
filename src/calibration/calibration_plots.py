"""Reproducible plots generated from actual calibration and threshold outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

from src.decision.decision_metrics import evaluate_threshold


def save_calibration_plots(
    labels: Any,
    probabilities: dict[str, np.ndarray],
    metrics: pd.DataFrame,
    output_dir: str | Path,
) -> list[str]:
    """Write calibration, probability-distribution, ROC, and PR diagnostics."""
    y = np.asarray(labels, dtype=int)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    files: list[str] = []

    fig, axis = plt.subplots(figsize=(10, 8))
    axis.plot([0, 1], [0, 1], "--", color="black", label="Perfect calibration")
    for name, scores in probabilities.items():
        observed, predicted = calibration_curve(
            y, scores, n_bins=10, strategy="uniform"
        )
        axis.plot(predicted, observed, marker="o", linewidth=1, label=name)
    axis.set(
        xlabel="Mean predicted probability",
        ylabel="Observed positive rate",
        title="Selection subset reliability diagrams (10 equal-width bins)",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axis.legend(fontsize=7, loc="best")
    files.append(_save(fig, destination / "reliability_diagrams.png"))

    prevalence = float(y.mean())
    score_metrics = metrics.set_index("model_id")
    for metric, filename, title, lower_is_better in (
        ("brier_score", "brier_score_comparison.png", "Brier score", True),
        ("log_loss", "log_loss_comparison.png", "Log loss", True),
        (
            "brier_skill_score_vs_dummy",
            "brier_skill_score_comparison.png",
            "Brier skill score vs training-prior dummy",
            False,
        ),
        (
            "expected_calibration_error",
            "ece_comparison.png",
            "Expected calibration error (10 equal-width bins)",
            True,
        ),
    ):
        ordered = score_metrics.sort_values(metric, ascending=lower_is_better)
        fig, axis = plt.subplots(figsize=(12, 6))
        axis.bar(ordered.index, ordered[metric], color="#4178a4")
        axis.set(
            title=f"Selection subset: {title}",
            ylabel=metric.replace("_", " "),
            xlabel="Configuration",
        )
        axis.tick_params(axis="x", labelrotation=70, labelsize=7)
        axis.axhline(0, color="black", linewidth=0.8)
        files.append(_save(fig, destination / filename))

    fig, axis = plt.subplots(figsize=(10, 7))
    for name, scores in probabilities.items():
        axis.scatter(
            float(np.mean(scores)),
            prevalence,
            label=name,
            alpha=0.8,
        )
    axis.axline((0, 0), slope=1, linestyle="--", color="black")
    axis.set(
        xlabel="Mean predicted probability",
        ylabel="Observed positive prevalence",
        title=f"Selection subset mean score vs observed prevalence ({prevalence:.3%})",
        xlim=(0, max(0.1, max(float(np.mean(p)) for p in probabilities.values()) * 1.1)),
        ylim=(0, max(0.1, prevalence * 1.6)),
    )
    axis.legend(fontsize=7, loc="best")
    files.append(_save(fig, destination / "mean_probability_vs_prevalence.png"))

    fig, axis = plt.subplots(figsize=(12, 7))
    for name, scores in probabilities.items():
        axis.hist(scores, bins=30, alpha=0.25, density=True, label=name)
    axis.set(
        xlabel="Predicted positive probability",
        ylabel="Density",
        title="Selection subset predicted probability distributions",
    )
    axis.legend(fontsize=7, loc="best")
    files.append(_save(fig, destination / "probability_distributions.png"))

    fig, axis = plt.subplots(figsize=(10, 8))
    for name, scores in probabilities.items():
        fpr, tpr, _ = roc_curve(y, scores)
        axis.plot(fpr, tpr, label=name)
    axis.plot([0, 1], [0, 1], "--", color="black", label="No discrimination")
    axis.set(
        xlabel="False positive rate",
        ylabel="True positive rate",
        title="Selection subset ROC curves",
    )
    axis.legend(fontsize=7, loc="best")
    files.append(_save(fig, destination / "combined_roc_curves.png"))

    fig, axis = plt.subplots(figsize=(10, 8))
    axis.axhline(prevalence, linestyle="--", color="black", label="No-skill prevalence")
    for name, scores in probabilities.items():
        precision, recall, _ = precision_recall_curve(y, scores)
        axis.plot(recall, precision, label=name)
    axis.set(
        xlabel="Recall",
        ylabel="Precision",
        title="Precision-recall curves on selection subset",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axis.legend(fontsize=7, loc="best")
    files.append(_save(fig, destination / "combined_precision_recall_curves.png"))

    if "calibration_intercept" in metrics and "calibration_slope" in metrics:
        fig, axis = plt.subplots(figsize=(10, 7))
        axis.scatter(metrics["calibration_slope"], metrics["calibration_intercept"])
        for row in metrics.itertuples():
            axis.annotate(row.model_id, (row.calibration_slope, row.calibration_intercept), fontsize=6)
        axis.axhline(0, linestyle="--", color="gray")
        axis.axvline(1, linestyle="--", color="gray")
        axis.set(
            xlabel="Calibration slope (ideal 1)",
            ylabel="Calibration intercept (ideal 0)",
            title="Calibration intercept and slope estimates",
        )
        files.append(_save(fig, destination / "calibration_intercept_slope.png"))
    return files


def save_threshold_plots(
    labels: Any,
    probabilities: Any,
    threshold_grid: pd.DataFrame,
    strategies: dict[str, Any],
    cost_comparison: pd.DataFrame,
    risk_table: pd.DataFrame | None,
    output_dir: str | Path,
) -> list[str]:
    """Write threshold trade-off, cost, PR operating-point, and risk plots."""
    y = np.asarray(labels, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    files: list[str] = []

    plots = (
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1-score"),
        ("f2", "F2-score"),
        ("balanced_accuracy", "Balanced accuracy"),
        ("false_positive_rate", "False positive rate"),
        ("claims_flagged_percent", "Claims flagged (%)"),
    )
    fig, axes = plt.subplots(4, 2, figsize=(14, 16))
    for axis, (metric, label) in zip(axes.flat, plots):
        axis.plot(threshold_grid["threshold"], threshold_grid[metric])
        axis.set(xlabel="Threshold", ylabel=label, title=f"{label} vs threshold")
        axis.grid(alpha=0.2)
    axes.flat[-1].axis("off")
    files.append(_save(fig, destination / "metrics_vs_threshold.png"))

    fig, axis = plt.subplots(figsize=(10, 7))
    for _, row in cost_comparison.iterrows():
        fn_cost = int(str(row["false_positive_to_false_negative_cost_ratio"]).split(":")[1])
        cost = threshold_grid["false_positives"] + fn_cost * threshold_grid["false_negatives"]
        axis.plot(threshold_grid["threshold"], cost, label=f"FP:FN = 1:{fn_cost}")
    axis.set(
        xlabel="Threshold",
        ylabel="Relative cost units",
        title="Selection subset hypothetical cost vs threshold (not financial estimates)",
    )
    axis.legend()
    files.append(_save(fig, destination / "cost_vs_threshold.png"))

    precision, recall, _ = precision_recall_curve(y, p)
    fig, axis = plt.subplots(figsize=(10, 8))
    axis.plot(recall, precision, label="Selected calibrated model")
    for name, result in strategies.items():
        if isinstance(result, dict) and "precision" in result and "recall" in result:
            axis.scatter(result["recall"], result["precision"], label=name)
    axis.axhline(float(y.mean()), linestyle="--", color="black", label="Prevalence reference")
    axis.set(
        xlabel="Recall",
        ylabel="Precision",
        title="Selection-subset PR curve and candidate operating points",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axis.legend(fontsize=8, loc="best")
    files.append(_save(fig, destination / "precision_recall_operating_points.png"))

    selected = strategies["C_maximize_f2"]
    default = strategies["A_default_0_5"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, item, title in (
        (axes[0], default, "Default threshold 0.5"),
        (axes[1], selected, "Selected F2 threshold"),
    ):
        matrix = np.array(
            [
                [item["true_negatives"], item["false_positives"]],
                [item["false_negatives"], item["true_positives"]],
            ]
        )
        axis.imshow(matrix, cmap="Blues")
        axis.set(
            xticks=[0, 1],
            yticks=[0, 1],
            xticklabels=["Predicted genuine", "Predicted positive"],
            yticklabels=["Actual genuine", "Actual positive"],
            title=title,
        )
        for row in range(2):
            for column in range(2):
                axis.text(column, row, str(matrix[row, column]), ha="center", va="center")
    fig.suptitle("Selection subset: default vs selected threshold")
    files.append(_save(fig, destination / "default_vs_selected_confusion_matrices.png"))

    if risk_table is not None:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].bar(risk_table["risk_category"], risk_table["claim_count"])
        axes[0].set(title="Claims per validated risk category", ylabel="Claims")
        axes[1].bar(
            risk_table["risk_category"],
            risk_table["observed_positive_rate"],
        )
        axes[1].set(
            title="Observed positive-label rate by category",
            ylabel="Observed rate",
        )
        files.append(_save(fig, destination / "risk_category_validation.png"))
    return files


def save_confusion_comparison(
    labels: Any,
    probabilities: Any,
    selected_threshold: float,
    output_path: str | Path,
    subset_name: str,
) -> str:
    """Plot default and frozen-selected confusion matrices for one subset."""
    y = np.asarray(labels, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    matrices = [
        evaluate_threshold(y, p, 0.5),
        evaluate_threshold(y, p, selected_threshold),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, result, title in zip(
        axes,
        matrices,
        ("Default threshold 0.5", f"Frozen threshold {selected_threshold:.4f}"),
    ):
        matrix = np.array(
            [
                [result["true_negatives"], result["false_positives"]],
                [result["false_negatives"], result["true_positives"]],
            ]
        )
        axis.imshow(matrix, cmap="Blues")
        axis.set(
            xticks=[0, 1],
            yticks=[0, 1],
            xticklabels=["Predicted genuine", "Predicted positive"],
            yticklabels=["Actual genuine", "Actual positive"],
            title=title,
        )
        for row in range(2):
            for column in range(2):
                axis.text(column, row, str(matrix[row, column]), ha="center", va="center")
    fig.suptitle(f"{subset_name} subset: default vs frozen selected threshold")

    return _save(fig, Path(output_path))


def _save(figure: plt.Figure, path: Path) -> str:
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return str(path)

