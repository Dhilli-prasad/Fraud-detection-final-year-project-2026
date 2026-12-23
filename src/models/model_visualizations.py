"""Create baseline validation plots from actual saved-in-memory predictions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve


def save_baseline_plots(
    model_results: dict[str, dict[str, Any]],
    true_labels: Any,
    output_dir: str | Path,
) -> list[Path]:
    """Write confusion, ROC, precision-recall, comparison, and score plots."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    labels = np.asarray(true_labels, dtype=int)
    model_names = [result["display_name"] for result in model_results.values()]
    output_paths: list[Path] = []
    class_names = ["Genuine (0)", "Fraud-positive (1)"]

    for slug, result in model_results.items():
        matrix = np.asarray(result["metrics"]["confusion_matrix"], dtype=int)
        figure, axis = plt.subplots(figsize=(6, 5))
        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=class_names,
            yticklabels=class_names,
            ax=axis,
        )
        axis.set(
            title=f"Validation confusion matrix — {result['display_name']}",
            xlabel="Predicted label",
            ylabel="Actual label",
        )
        figure.tight_layout()
        path = destination / f"confusion_matrix_{slug}.png"
        figure.savefig(path, dpi=160)
        plt.close(figure)
        output_paths.append(path)

    figure, axis = plt.subplots(figsize=(8, 6))
    for result in model_results.values():
        false_positive_rate, true_positive_rate, _ = roc_curve(
            labels, result["probabilities"], pos_label=1
        )
        axis.plot(
            false_positive_rate,
            true_positive_rate,
            label=(
                f"{result['display_name']} "
                f"(AUC {result['metrics']['roc_auc']:.3f})"
            ),
        )
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="No-skill")
    axis.set(
        title="Validation ROC curves",
        xlabel="False positive rate",
        ylabel="True positive rate",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    axis.legend(loc="lower right")
    figure.tight_layout()
    path = destination / "combined_roc_curves.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    output_paths.append(path)

    prevalence = float(labels.mean())
    figure, axis = plt.subplots(figsize=(8, 6))
    for result in model_results.values():
        precision, recall, _ = precision_recall_curve(
            labels, result["probabilities"], pos_label=1
        )
        axis.plot(
            recall,
            precision,
            label=(
                f"{result['display_name']} "
                f"(AP {result['metrics']['average_precision']:.3f})"
            ),
        )
    axis.axhline(
        prevalence,
        linestyle="--",
        color="black",
        label=f"No-skill prevalence ({prevalence:.3f})",
    )
    axis.set(
        title="Validation precision-recall curves",
        xlabel="Recall",
        ylabel="Precision",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    axis.legend(loc="best")
    figure.tight_layout()
    path = destination / "combined_precision_recall_curves.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    output_paths.append(path)

    comparison = pd.DataFrame(
        {
            "Model": model_names,
            "Average Precision": [
                result["metrics"]["average_precision"]
                for result in model_results.values()
            ],
        }
    ).sort_values("Average Precision", ascending=True)
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.barh(comparison["Model"], comparison["Average Precision"], color="#4472C4")
    axis.axvline(
        prevalence,
        linestyle="--",
        color="black",
        label=f"Validation prevalence ({prevalence:.3f})",
    )
    axis.set(
        title="Validation Average Precision (primary comparison metric)",
        xlabel="Average Precision — higher is better",
        xlim=(0, 1),
    )
    axis.legend(loc="lower right")
    figure.tight_layout()
    path = destination / "model_comparison_average_precision.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    output_paths.append(path)

    figure, axes = plt.subplots(
        nrows=len(model_results),
        ncols=1,
        figsize=(9, max(3.2 * len(model_results), 8)),
        sharex=True,
    )
    axes_array = np.atleast_1d(axes)
    bins = np.linspace(0.0, 1.0, 21)
    for axis, result in zip(axes_array, model_results.values()):
        probabilities = np.asarray(result["probabilities"])
        for class_value, class_label, color in (
            (0, "Genuine (0)", "#4472C4"),
            (1, "Fraud-positive (1)", "#C0504D"),
        ):
            class_probabilities = probabilities[labels == class_value]
            if class_probabilities.size:
                axis.hist(
                    class_probabilities,
                    bins=bins,
                    density=True,
                    alpha=0.55,
                    label=class_label,
                    color=color,
                )
        axis.set_ylabel("Density")
        axis.set_title(result["display_name"])
        axis.legend(loc="upper right")
    axes_array[-1].set_xlabel("Predicted probability of FraudFound = 1")
    figure.suptitle("Validation positive-class probability distributions", y=1.0)
    figure.tight_layout()
    path = destination / "validation_probability_distributions.png"
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    output_paths.append(path)

    return output_paths
