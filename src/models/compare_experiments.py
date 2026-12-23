"""Compare imbalance experiments and write validation-only reports and plots."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


_DELTA_METRICS = (
    "average_precision",
    "precision",
    "recall",
    "f1",
    "brier_score",
)


def _metric_delta(
    metric: str,
    variant_metrics: dict[str, Any],
    baseline_metrics: dict[str, Any],
) -> float | None:
    if metric == "precision" and (
        not variant_metrics["precision_defined"]
        or not baseline_metrics["precision_defined"]
    ):
        return None
    return float(variant_metrics[metric]) - float(baseline_metrics[metric])


def _json_safe(value: Any) -> Any:
    """Convert NumPy values and estimator sentinels to strict JSON values."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def build_comparison_frame(
    results: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """Create the 16-configuration table and deltas from each matching baseline."""
    records: list[dict[str, Any]] = []
    for model_id, result in results.items():
        metrics = result["metrics"]
        counts_before = result["training_class_counts_before"]
        counts_after = result["training_class_counts_after"]
        baseline = (
            results[f"{result['algorithm']}__unweighted"]["metrics"]
            if result["strategy"] not in {"unweighted", "dummy"}
            else metrics
        )
        record: dict[str, Any] = {
            "model_id": model_id,
            "algorithm": result["algorithm_name"],
            "strategy": result["strategy_name"],
            **{
                metric: metrics[metric]
                for metric in (
                    "accuracy",
                    "balanced_accuracy",
                    "precision",
                    "recall",
                    "f1",
                    "roc_auc",
                    "average_precision",
                    "brier_score",
                    "precision_defined",
                    "predicted_positive_count",
                    "actual_positive_detected",
                    "false_positive_count",
                    "confusion_matrix",
                )
            },
            "training_duration_seconds": result["training_duration_seconds"],
            "training_class_0_before": counts_before["0"],
            "training_class_1_before": counts_before["1"],
            "training_class_0_after": counts_after["0"],
            "training_class_1_after": counts_after["1"],
            "sampling_ratio": result.get("sampling_ratio"),
            "weighting": json.dumps(
                _json_safe(result.get("weighting")),
                sort_keys=True,
                allow_nan=False,
            ),
            "strategy_parameters": json.dumps(
                _json_safe(result.get("strategy_parameters", {})),
                sort_keys=True,
                allow_nan=False,
            ),
        }
        for metric in _DELTA_METRICS:
            record[f"delta_{metric}_vs_unweighted"] = _metric_delta(
                metric, metrics, baseline
            )
        records.append(record)

    return pd.DataFrame(records).sort_values(
        ["average_precision", "recall"],
        ascending=[False, False],
        kind="stable",
    )


def _format_table(frame: pd.DataFrame, columns: list[str]) -> str:
    """Render a small Markdown table without the optional tabulate package."""
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    rows = []
    for record in frame[columns].to_dict(orient="records"):
        cells = []
        for value in record.values():
            if pd.isna(value):
                cells.append("N/A")
            elif isinstance(value, (float, np.floating)):
                cells.append(f"{float(value):.4f}")
            else:
                cells.append(str(value))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, separator, *rows])


def _save_plots(
    results: dict[str, dict[str, Any]],
    comparison: pd.DataFrame,
    validation_labels: Any,
    plot_dir: Path,
) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import precision_recall_curve

    plot_dir.mkdir(parents=True, exist_ok=True)
    labels = np.asarray(validation_labels, dtype=int)
    prevalence = float(labels.mean())
    paths: list[Path] = []

    strategy_counts: dict[str, tuple[dict[str, int], dict[str, int]]] = {}
    for result in results.values():
        strategy = result["strategy"]
        if strategy in {"dummy"} or strategy in strategy_counts:
            continue
        strategy_counts[strategy] = (
            result["training_class_counts_before"],
            result["training_class_counts_after"],
        )
    strategy_order = [
        "unweighted",
        "class_weight",
        "smotenc",
        "random_undersampling",
    ]
    strategy_labels = {
        "unweighted": "Unweighted baseline",
        "class_weight": "Class weighting",
        "smotenc": "SMOTENC",
        "random_undersampling": "Random undersampling",
    }
    positions = np.arange(len(strategy_order))
    width = 0.36
    figure, axes = plt.subplots(1, 2, figsize=(14, 6))
    for axis, class_id, class_label, color in (
        (axes[0], "0", "Genuine (0)", "#4472C4"),
        (axes[1], "1", "Positive (1)", "#C0504D"),
    ):
        before_values = [strategy_counts[key][0][class_id] for key in strategy_order]
        after_values = [strategy_counts[key][1][class_id] for key in strategy_order]
        axis.bar(
            positions - width / 2,
            before_values,
            width=width,
            color=color,
            alpha=0.55,
            label="Before",
        )
        axis.bar(
            positions + width / 2,
            after_values,
            width=width,
            color=color,
            edgecolor="black",
            linewidth=0.5,
            label="After",
        )
        axis.set_xticks(positions, [strategy_labels[key] for key in strategy_order])
        axis.set_ylabel("Training records (log scale)")
        axis.set_yscale("log")
        axis.set_title(class_label)
        axis.legend()
    figure.suptitle("Training class counts before and after each strategy")
    figure.tight_layout()
    path = plot_dir / "training_class_counts_before_after.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    paths.append(path)

    chart_metrics = (
        ("average_precision", "Average Precision", "higher"),
        ("recall", "Recall at threshold 0.5", "higher"),
        ("f1", "F1-score at threshold 0.5", "higher"),
        ("roc_auc", "ROC-AUC", "higher"),
        ("brier_score", "Brier score", "lower"),
    )
    for metric, title, direction in chart_metrics:
        ordered = comparison.sort_values(metric, ascending=True, kind="stable")
        figure, axis = plt.subplots(figsize=(12, max(6, len(ordered) * 0.35)))
        axis.barh(ordered["model_id"], ordered[metric], color="#4472C4")
        if metric == "average_precision":
            axis.axvline(
                prevalence,
                linestyle="--",
                color="black",
                label=f"Validation prevalence ({prevalence:.4f})",
            )
            axis.legend(loc="lower right")
        axis.set(
            title=f"{title} comparison ({direction} is better)",
            xlabel=title,
        )
        figure.tight_layout()
        path = plot_dir / f"comparison_{metric}.png"
        figure.savefig(path, dpi=160)
        plt.close(figure)
        paths.append(path)

    figure, axis = plt.subplots(figsize=(9, 7))
    strategy_colors = {
        "unweighted": "#4472C4",
        "class_weight": "#70AD47",
        "smotenc": "#ED7D31",
        "random_undersampling": "#A64D79",
    }
    for strategy in strategy_order:
        subset = comparison.loc[
            comparison["model_id"].str.endswith(f"__{strategy}")
        ]
        if subset.empty:
            continue
        axis.scatter(
            subset["recall"],
            subset["precision"],
            label=strategy_labels[strategy],
            color=strategy_colors[strategy],
            s=70,
        )
        for _, record in subset.iterrows():
            axis.annotate(
                record["algorithm"].replace(" ", "\n"),
                (record["recall"], record["precision"]),
                xytext=(4, 3),
                textcoords="offset points",
                fontsize=7,
            )
    axis.set(
        title="Validation precision versus recall at threshold 0.5",
        xlabel="Recall",
        ylabel="Precision",
        xlim=(-0.02, 1),
        ylim=(-0.02, 1),
    )
    axis.legend(loc="best")
    figure.tight_layout()
    path = plot_dir / "precision_vs_recall.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    paths.append(path)

    figure, axis = plt.subplots(figsize=(11, 8))
    for model_id, result in results.items():
        precision, recall, _ = precision_recall_curve(
            labels, result["probabilities"], pos_label=1
        )
        axis.plot(
            recall,
            precision,
            linewidth=1.1,
            label=(
                f"{result['algorithm_name']} / {result['strategy_name']} "
                f"(AP {result['metrics']['average_precision']:.3f})"
            ),
        )
    axis.axhline(
        prevalence,
        linestyle="--",
        color="black",
        label=f"No-skill prevalence ({prevalence:.4f})",
    )
    axis.set(
        title="Validation precision-recall curves",
        xlabel="Recall",
        ylabel="Precision",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    axis.legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize=7)
    figure.tight_layout()
    path = plot_dir / "precision_recall_curves.png"
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    paths.append(path)

    for model_id, result in results.items():
        matrix = np.asarray(result["metrics"]["confusion_matrix"], dtype=int)
        figure, axis = plt.subplots(figsize=(6, 5))
        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Genuine (0)", "Positive (1)"],
            yticklabels=["Genuine (0)", "Positive (1)"],
            ax=axis,
        )
        axis.set(
            title=f"Validation confusion matrix\n{result['display_name']}",
            xlabel="Predicted label",
            ylabel="Actual label",
        )
        figure.tight_layout()
        path = plot_dir / f"confusion_matrix_{model_id}.png"
        figure.savefig(path, dpi=160)
        plt.close(figure)
        paths.append(path)

    model_items = list(results.items())
    columns = 4
    rows = int(np.ceil(len(model_items) / columns))
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(4.5 * columns, 3.2 * rows),
        squeeze=False,
    )
    for axis, (model_id, result) in zip(axes.flat, model_items):
        probabilities = np.asarray(result["probabilities"])
        for class_value, class_label, color in (
            (0, "Genuine (0)", "#4472C4"),
            (1, "Positive (1)", "#C0504D"),
        ):
            class_values = probabilities[labels == class_value]
            if class_values.size:
                axis.hist(
                    class_values,
                    bins=np.linspace(0, 1, 21),
                    density=True,
                    alpha=0.55,
                    label=class_label,
                    color=color,
                )
        axis.set_title(result["display_name"], fontsize=8)
        axis.set_xlim(0, 1)
        axis.tick_params(labelsize=7)
    for axis in axes.flat[len(model_items) :]:
        axis.set_visible(False)
    handles, legend_labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, legend_labels, loc="upper right")
    figure.suptitle("Validation positive-class probability distributions")
    figure.tight_layout(rect=(0, 0, 0.93, 0.96))
    path = plot_dir / "validation_probability_distributions.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    paths.append(path)

    return [str(path) for path in paths]


def write_experiment_outputs(
    results: dict[str, dict[str, Any]],
    validation_labels: Any,
    experiment_metadata: dict[str, Any],
    report_dir: str | Path,
) -> pd.DataFrame:
    """Write the full comparison, machine-readable metrics, report, and plots."""
    destination = Path(report_dir)
    destination.mkdir(parents=True, exist_ok=True)
    comparison = build_comparison_frame(results)
    comparison.to_csv(destination / "experiment_comparison.csv", index=False)
    plot_paths = _save_plots(
        results, comparison, validation_labels, destination / "plots"
    )

    model_metadata: dict[str, Any] = {}
    for model_id, result in results.items():
        model_metadata[model_id] = {
            "algorithm": result["algorithm"],
            "strategy": result["strategy"],
            "validation_metrics": result["metrics"],
            "training_duration_seconds": result["training_duration_seconds"],
            "training_class_counts_before": result["training_class_counts_before"],
            "training_class_counts_after": result["training_class_counts_after"],
            "sampling_ratio": result.get("sampling_ratio"),
            "weighting": result.get("weighting"),
            "strategy_parameters": result.get("strategy_parameters", {}),
            "artifact_path": result.get("artifact_path"),
        }
    ap_candidates = comparison.loc[
        comparison["strategy"] != "Dummy reference"
    ].head(3)
    recall_candidate = comparison.loc[
        comparison["strategy"] != "Dummy reference"
    ].sort_values(["recall", "average_precision"], ascending=[False, False]).iloc[0]
    metrics_payload = {
        **experiment_metadata,
        "experiment_status": "experimental_imbalance_comparison_not_calibrated",
        "validation_only": True,
        "final_test_accessed": False,
        "primary_comparison_metric": "average_precision",
        "threshold": 0.5,
        "validation_positive_prevalence": float(
            np.asarray(validation_labels, dtype=int).mean()
        ),
        "models": model_metadata,
        "calibration_candidates_by_average_precision": ap_candidates[
            "model_id"
        ].tolist(),
        "recall_oriented_calibration_candidate": recall_candidate["model_id"],
        "plot_files": plot_paths,
    }
    (destination / "metrics.json").write_text(
        json.dumps(_json_safe(metrics_payload), indent=2, allow_nan=False),
        encoding="utf-8",
    )

    baseline_values = {
        algorithm: results[f"{algorithm}__unweighted"]["metrics"]
        for algorithm in (
            "logistic_regression",
            "random_forest",
            "xgboost",
            "lightgbm",
        )
    }
    strategy_rows = comparison.loc[
        comparison["strategy"].isin(
            ["Class weighting", "SMOTENC", "Random undersampling"]
        )
    ]
    best_strategy_by_algorithm: list[str] = []
    for algorithm, display_name in (
        ("logistic_regression", "Logistic Regression"),
        ("random_forest", "Random Forest"),
        ("xgboost", "XGBoost"),
        ("lightgbm", "LightGBM"),
    ):
        subset = strategy_rows.loc[strategy_rows["algorithm"] == display_name]
        best = subset.sort_values(
            "average_precision", ascending=False, kind="stable"
        ).iloc[0]
        baseline_ap = baseline_values[algorithm]["average_precision"]
        delta = float(best["average_precision"]) - float(baseline_ap)
        outcome = (
            "improved"
            if delta > 1e-12
            else "matched"
            if abs(delta) <= 1e-12
            else "declined"
        )
        best_strategy_by_algorithm.append(
            f"- **{display_name}:** best imbalance variant is "
            f"{best['strategy']} (AP {best['average_precision']:.4f}), "
            f"{outcome} by {delta:+.4f} versus its unweighted baseline "
            f"(AP {baseline_ap:.4f})."
        )

    calibration_candidates = ap_candidates.copy()
    if recall_candidate["model_id"] not in set(
        calibration_candidates["model_id"]
    ):
        calibration_candidates = pd.concat(
            [calibration_candidates, recall_candidate.to_frame().T],
            ignore_index=True,
        )
    summary_columns = [
        "model_id",
        "average_precision",
        "precision",
        "recall",
        "f1",
        "brier_score",
    ]
    candidate_table = _format_table(calibration_candidates, summary_columns)
    key_table = _format_table(
        comparison,
        [
            "model_id",
            "accuracy",
            "balanced_accuracy",
            "precision",
            "precision_defined",
            "recall",
            "f1",
            "roc_auc",
            "average_precision",
            "brier_score",
            "predicted_positive_count",
            "actual_positive_detected",
            "false_positive_count",
            "training_duration_seconds",
        ],
    )
    confusion_table = _format_table(
        pd.DataFrame(
            [
                {
                    "model_id": model_id,
                    "confusion_matrix_actual_rows_predicted_columns": json.dumps(
                        result["metrics"]["confusion_matrix"]
                    ),
                }
                for model_id, result in results.items()
            ]
        ),
        ["model_id", "confusion_matrix_actual_rows_predicted_columns"],
    )
    weight_rows = []
    for model_id, result in results.items():
        if result["strategy"] != "class_weight":
            continue
        weighting = result["weighting"]
        class_weights = weighting.get("effective_class_weights", {})
        weight_rows.append(
            {
                "model_id": model_id,
                "weighting_parameter": weighting["parameter"],
                "class_0_weight": class_weights.get("0"),
                "class_1_weight": class_weights.get("1"),
                "scale_pos_weight": weighting.get("configured_value")
                if weighting["parameter"] == "scale_pos_weight"
                else None,
            }
        )
    weight_table = _format_table(
        pd.DataFrame(weight_rows),
        [
            "model_id",
            "weighting_parameter",
            "class_0_weight",
            "class_1_weight",
            "scale_pos_weight",
        ],
    )
    delta_table = _format_table(
        comparison.loc[comparison["strategy"] != "Dummy reference"],
        [
            "model_id",
            "delta_average_precision_vs_unweighted",
            "delta_precision_vs_unweighted",
            "delta_recall_vs_unweighted",
            "delta_f1_vs_unweighted",
            "delta_brier_score_vs_unweighted",
        ],
    )
    distribution_table = _format_table(
        comparison.loc[
            comparison["model_id"].str.endswith("__unweighted")
            | comparison["model_id"].str.endswith("__class_weight")
            | comparison["model_id"].str.endswith("__smotenc")
            | comparison["model_id"].str.endswith("__random_undersampling")
        ].drop_duplicates(
            subset=[
                "strategy",
                "training_class_0_before",
                "training_class_1_before",
                "training_class_0_after",
                "training_class_1_after",
            ]
        ),
        [
            "strategy",
            "training_class_0_before",
            "training_class_1_before",
            "training_class_0_after",
            "training_class_1_after",
        ],
    )
    report = f"""# Step 6 — Imbalance experiment report

## Scope and safeguards

This is a validation-only comparison of four classifiers and four imbalance
approaches. The four unweighted model pipelines are the previously saved Step 5
baselines; their validation metrics were reproduced from the existing local
artifacts. The additional 12 pipelines were fitted on 1994 training rows and
evaluated on the unchanged 1995 validation rows. The final-test file was not
opened. Every configuration uses the approved Step 4 23-feature allowlist;
`FraudFound`, `PolicyNumber`, and `Year` are not model predictors. The target
is used only as `y`, and `Year` is used only for the existing partition check.

The fixed classification threshold is 0.5. Average Precision is the primary
comparison measure; the precision-recall charts use the original validation
positive prevalence ({metrics_payload['validation_positive_prevalence']:.4f})
as the no-skill reference. No calibration, threshold optimization, or
weighting-plus-resampling combination was performed.

## Training distributions

The original training counts were
{experiment_metadata['training_split']['class_counts']['0']} genuine-labelled
and {experiment_metadata['training_split']['class_counts']['1']} positive
examples. `sampling_ratio=0.5` means a target minority-to-majority count ratio
of approximately 1:2 after sampling. Integer counts may make an oversampled
ratio differ slightly from exactly 0.5.

{distribution_table}

Random undersampling discarded
{experiment_metadata['training_split']['class_counts']['0'] - int(comparison.loc[comparison['strategy'] == 'Random undersampling', 'training_class_0_after'].iloc[0])}
majority-class training rows. Those are historical examples no longer seen by
those model fits. SMOTENC adds synthetic minority feature rows; they are not
real claims and must never be treated as such.

## Class weighting and resampling

- Logistic Regression and Random Forest use `class_weight="balanced"`. The
  effective class weights are calculated from the training split only as
  `n_samples / (n_classes * class_count)`.
- XGBoost uses `scale_pos_weight = n_genuine / n_positive`, calculated from
  training labels only.
- LightGBM uses only `scale_pos_weight` with its other imbalance weighting
  options disabled.

Actual fitted weight settings, calculated from training labels only:

{weight_table}

- SMOTENC imputes missing values, scales numeric fields for neighbor-distance
  calculation, ordinal-encodes categorical fields, applies SMOTENC at the
  configured ratio, then one-hot encodes categories. The entire sequence is
  inside an `imblearn.pipeline.Pipeline`, so resampling occurs only during
  fit. Categorical values are checked against the training category codes.
- For future cross-validation, pass the complete pipeline to the CV routine;
  each fold will then fit its imputers, encoders, scaler, and sampler only on
  that fold's training portion.
- Random undersampling uses the same fixed ratio and training-only pipeline
  placement. Its removed row count is recorded in model metadata.

Weighting and resampling alter how the learner sees the class balance. They
can improve ranking or recall, but can also distort raw probability estimates;
these probabilities are **not calibrated**. Calibration is deferred to Step
7. SMOTENC can create unrealistic combinations across otherwise valid feature
values, so synthetic rows are a modeling device, not evidence about claims.

## Complete validation comparison

Precision and recall are both shown because a higher recall can come with more
false positives. A precision value of zero with `precision_defined=false`
means the model predicted no positives at threshold 0.5. Higher recall alone
does not establish better overall discrimination; compare it with Average
Precision and ROC-AUC.

{key_table}

### Confusion matrices

Each matrix is ordered as actual rows `[genuine (0), positive (1)]` and
predicted columns in the same order:

{confusion_table}

## Change versus each unweighted baseline

The deltas below are **variant minus its matching algorithm's unweighted
baseline**. A positive delta is an increase; for Brier score, negative is
better.

{delta_table}

### Best imbalance variant by algorithm

{chr(10).join(best_strategy_by_algorithm)}

## Candidates to carry into Step 7 calibration

These are the top three non-dummy configurations by validation Average
Precision, plus the most recall-oriented variant as a separate sensitivity
candidate. These are calibration candidates to investigate, not final-model
selections:

{candidate_table}

Calibration candidates should be reviewed with their precision, recall,
confusion matrix, Brier score, subgroup risks, and temporal limitations—not
Average Precision alone. Repeatedly choosing configurations on the same 1995
validation set can overfit decisions to that set, making the apparent winner
look better than it may be on new data.

## Limitations

The benchmark has 15,420 historical records from 1994–1996, no claim amount,
no linked images, and uncertain label provenance. The temporal split is useful
for this historical experiment but cannot establish performance on current
or Indian insurance claims. Weak results may reflect limited predictors,
changes between years, label noise, or the feature-availability uncertainty
documented in the Step 4 matrix. A model score is not proof of fraud.

No final-test data, calibration, threshold selection, SHAP, multimodal
combination, or MLOps was used. Keep the 1996 partition sealed for a later,
single final evaluation after development decisions are locked.

## Outputs

- Full table: `experiment_comparison.csv`
- Machine-readable metrics and metadata: `metrics.json`
- Actual-output charts: `plots/`
- Complete experimental pipelines and per-model metadata:
  `artifacts/imbalance_experiments/`
"""
    (destination / "IMBALANCE_EXPERIMENT_REPORT.md").write_text(
        report, encoding="utf-8"
    )
    return comparison

