"""Fit baseline pipelines on training rows and evaluate on validation rows only."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

import pandas as pd

from src.models.baseline_models import build_baseline_pipelines
from src.models.model_evaluation import evaluate_estimator
from src.models.model_registry import save_model_artifact
from src.models.model_visualizations import save_baseline_plots
from src.preprocessing.schema_validator import load_config


_METRIC_COLUMNS = [
    "Model Name",
    "Accuracy",
    "Balanced Accuracy",
    "Precision",
    "Recall",
    "F1-score",
    "ROC-AUC",
    "Average Precision",
    "Brier Score",
    "Training Duration (seconds)",
]


def _validate_development_path(path: str | Path) -> Path:
    """Reject holdout paths before a development loader opens them."""
    candidate = Path(path).expanduser()
    components = {
        Path(component).stem.casefold().replace("-", "_")
        for component in candidate.parts
    }
    if components & {"holdout", "test", "final_test"}:
        raise ValueError(f"Final-test/holdout paths are forbidden in baseline training: {candidate}")
    if not candidate.is_file():
        raise FileNotFoundError(f"Development split not found: {candidate}")
    return candidate


def load_development_splits(
    training_path: str | Path,
    validation_path: str | Path,
    preprocessing_config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Load only training/validation allowlisted columns; never open a test file."""
    training_file = _validate_development_path(training_path)
    validation_file = _validate_development_path(validation_path)
    if training_file.resolve() == validation_file.resolve():
        raise ValueError("Training and validation paths must be different files.")

    dataset_config = preprocessing_config["dataset"]
    feature_config = preprocessing_config["features"]
    target_column = dataset_config["target_column"]
    year_column = dataset_config["year_column"]
    features = list(feature_config["primary"])
    if len(features) != len(set(features)):
        raise ValueError("The configured primary feature list contains duplicates.")
    if target_column in features or "PolicyNumber" in features:
        raise ValueError("Target and PolicyNumber must not be predictive features.")
    required = features + [target_column, year_column]
    train_frame = pd.read_csv(
        training_file, usecols=required, low_memory=False
    ).loc[:, required]
    validation_frame = pd.read_csv(
        validation_file, usecols=required, low_memory=False
    ).loc[:, required]

    configured_splits = preprocessing_config["splits"]
    for name, frame in (
        ("train", train_frame),
        ("validation", validation_frame),
    ):
        if frame[target_column].isna().any():
            raise ValueError(f"{name} target contains missing values.")
        values = set(frame[target_column].unique().tolist())
        if values != {0, 1}:
            raise ValueError(
                f"{name} target must contain encoded classes 0 and 1; found {values}."
            )
        expected_years = set(configured_splits[name])
        observed_years = set(frame[year_column].unique().tolist())
        if observed_years != expected_years:
            raise ValueError(
                f"{name} split years differ from Step 4 configuration: "
                f"expected {expected_years}, got {observed_years}."
            )

    return (
        train_frame.loc[:, features],
        train_frame[target_column].astype(int),
        validation_frame.loc[:, features],
        validation_frame[target_column].astype(int),
    )


def _validate_run_config(config: dict[str, Any]) -> None:
    """Enforce the fixed baseline threshold and test-free data configuration."""
    evaluation = config["evaluation"]
    if float(evaluation["threshold"]) != 0.5:
        raise ValueError("Baseline classification threshold must remain fixed at 0.5.")
    if evaluation["primary_comparison_metric"] != "average_precision":
        raise ValueError("Average Precision must remain the primary comparison metric.")
    data_config = config["data"]
    forbidden_keys = [
        key
        for key in data_config
        if "test" in key.casefold() or "holdout" in key.casefold()
    ]
    if forbidden_keys:
        raise ValueError(
            "Baseline configuration must not contain final-test/holdout paths: "
            f"{forbidden_keys}"
        )


def _ensure_output_directories(
    artifact_dir: str | Path,
    report_dir: str | Path,
    overwrite: bool,
) -> None:
    """Avoid replacing an existing experiment unless explicitly requested."""
    for directory in (Path(artifact_dir), Path(report_dir)):
        if directory.exists() and any(directory.iterdir()) and not overwrite:
            raise FileExistsError(
                f"Output directory is not empty: {directory}. "
                "Inspect it or rerun with --overwrite."
            )
    Path(artifact_dir).mkdir(parents=True, exist_ok=True)
    Path(report_dir).mkdir(parents=True, exist_ok=True)


def _class_counts(labels: pd.Series) -> dict[str, int]:
    return {
        str(int(value)): int(count)
        for value, count in labels.value_counts().sort_index().items()
    }


def _dataset_fingerprint(training_path: str | Path) -> dict[str, str]:
    """Fingerprint only the training split, never the final-test file."""
    digest = hashlib.sha256(Path(training_path).read_bytes()).hexdigest()
    return {
        "scope": "training_split_file",
        "algorithm": "sha256",
        "value": digest,
    }


def _library_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": version("numpy"),
        "pandas": version("pandas"),
        "scikit-learn": version("scikit-learn"),
        "xgboost": version("xgboost"),
        "lightgbm": version("lightgbm"),
        "joblib": version("joblib"),
    }


def _comparison_frame(model_results: dict[str, dict[str, Any]]) -> pd.DataFrame:
    records = []
    for result in model_results.values():
        metrics = result["metrics"]
        records.append(
            {
                "Model Name": result["display_name"],
                "Accuracy": metrics["accuracy"],
                "Balanced Accuracy": metrics["balanced_accuracy"],
                "Precision": metrics["precision"],
                "Recall": metrics["recall"],
                "F1-score": metrics["f1"],
                "ROC-AUC": metrics["roc_auc"],
                "Average Precision": metrics["average_precision"],
                "Brier Score": metrics["brier_score"],
                "Training Duration (seconds)": result["training_duration_seconds"],
            }
        )
    return pd.DataFrame(records, columns=_METRIC_COLUMNS).sort_values(
        "Average Precision", ascending=False, kind="stable"
    )


def _comparison_markdown(comparison: pd.DataFrame) -> str:
    """Render the metric table without depending on optional tabulate."""
    header = "| " + " | ".join(comparison.columns) + " |"
    separator = "| " + " | ".join("---" for _ in comparison.columns) + " |"
    rows = []
    for record in comparison.to_dict(orient="records"):
        cells = [
            str(record[column])
            if column == "Model Name"
            else f"{float(record[column]):.4f}"
            for column in comparison.columns
        ]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, separator, *rows])


def _write_baseline_report(
    report_path: Path,
    model_results: dict[str, dict[str, Any]],
    comparison: pd.DataFrame,
    training_labels: pd.Series,
    validation_labels: pd.Series,
    training_years: list[int],
    validation_years: list[int],
    threshold: float,
    selected_features: list[str],
    random_seed: int,
) -> None:
    """Write a beginner-friendly report using only actual validation outputs."""
    prevalence = float(validation_labels.mean())
    best_ap = max(
        model_results.values(),
        key=lambda result: result["metrics"]["average_precision"],
    )
    best_recall = max(
        model_results.values(), key=lambda result: result["metrics"]["recall"]
    )
    best_brier = min(
        model_results.values(), key=lambda result: result["metrics"]["brier_score"]
    )
    lines = [
        "# Baseline model report",
        "",
        "## Scope and safeguards",
        "",
        "These are experimental baselines evaluated on the 1995 validation split. "
        "They are not calibrated production models and do not establish that a "
        "claim is fraudulent. The 1996 final-test file was not opened by the "
        "training program.",
        "",
        f"- Training rows: {len(training_labels):,} from {training_years}.",
        f"- Validation rows: {len(validation_labels):,} from {validation_years}.",
        f"- Validation fraud-positive prevalence: {prevalence:.4%}.",
        f"- Fixed classification threshold: {threshold:.2f}; it was not optimized.",
        f"- Random seed: {random_seed}.",
        "- Positive-class probability is explicitly selected for `FraudFound = 1`.",
        "- No class weighting, resampling, calibration, or model tuning was used.",
        "- Average Precision is the primary comparison metric because the labels "
        "are imbalanced.",
        "",
        "## Step 4 feature set",
        "",
        "The approved 23-column feature allowlist was used for every model. "
        "`PolicyNumber` and `FraudFound` were not included in transformer inputs; "
        "`Year` was used only to verify the split.",
        "",
        "```text",
        ", ".join(selected_features),
        "```",
        "",
        "## Validation comparison",
        "",
        _comparison_markdown(comparison),
        "",
        "Higher Average Precision is the primary ranking criterion. The highest "
        f"validation Average Precision is **{best_ap['display_name']}** "
        f"({best_ap['metrics']['average_precision']:.4f}); this is a candidate "
        "for further research, not a production-model selection.",
        "",
        f"Highest recall at the fixed threshold: **{best_recall['display_name']}** "
        f"({best_recall['metrics']['recall']:.4f}). Lowest Brier score: "
        f"**{best_brier['display_name']}** "
        f"({best_brier['metrics']['brier_score']:.4f}).",
        "",
        "Precision describes how many claims flagged positive were actually "
        "positive in this labeled validation set; recall describes how many "
        "positive labels the model found. Increasing recall can also increase "
        "false positives. The Brier score summarizes probability error, with "
        "lower values better; it is not a calibration guarantee.",
        "",
        "## Confusion matrices at threshold 0.5",
        "",
        "Rows are actual classes and columns are predicted classes; the order is "
        "`[genuine (0), fraud-positive (1)]`.",
        "",
    ]
    for result in model_results.values():
        matrix = result["metrics"]["confusion_matrix"]
        tn, fp = matrix[0]
        fn, tp = matrix[1]
        lines.extend(
            [
                f"### {result['display_name']}",
                "",
                f"| | Predicted genuine | Predicted fraud-positive |",
                f"|---|---:|---:|",
                f"| Actual genuine | {tn} | {fp} |",
                f"| Actual fraud-positive | {fn} | {tp} |",
                "",
            ]
        )
        if not result["metrics"]["precision_defined"]:
            lines.append(
                "No positive claims were predicted. Precision is mathematically "
                "undefined; the metrics record it as 0 with "
                "`precision_defined=false`."
            )
            lines.append("")

    lines.extend(
        [
            "## Beginner's guide to the algorithms",
            "",
            "- **Dummy Majority Prior:** always predicts the majority class, while "
            "reporting the training class prevalence as its probability. This is "
            "a simple reference, not a learning model.",
            "- **Logistic Regression:** learns a weighted linear combination of "
            "features and converts it to a probability. It is a useful, relatively "
            "simple baseline.",
            "- **Random Forest:** averages many decision trees trained on "
            "different samples/features. It can model nonlinear patterns but is "
            "less directly interpretable than a single tree.",
            "- **XGBoost:** builds trees sequentially, with later trees correcting "
            "earlier errors.",
            "- **LightGBM:** also builds boosted trees, using a fast, leaf-wise "
            "growth strategy.",
            "",
            "## Baseline hyperparameters",
            "",
        ]
    )
    for result in model_results.values():
        parameters = json.dumps(
            result["configured_parameters"], sort_keys=True, default=str
        )
        lines.append(f"- **{result['display_name']}:** `{parameters}`.")
    lines.extend(
        [
            "",
            "## Metrics in plain language",
            "",
            "- **Accuracy:** fraction of all validation claims classified "
            "correctly. It can look high when genuine claims dominate.",
            "- **Balanced accuracy:** average recall for genuine and positive "
            "classes, giving both classes equal importance.",
            "- **Precision:** among claims predicted positive, the fraction with "
            "a positive dataset label.",
            "- **Recall:** among positive dataset labels, the fraction detected.",
            "- **F1-score:** harmonic balance of precision and recall.",
            "- **ROC-AUC:** measures how well positive claims are ranked above "
            "genuine claims across thresholds.",
            "- **Average Precision:** summarizes the precision-recall ranking; "
            "this is the primary metric for this imbalanced dataset.",
            "- **Brier score:** mean squared error of the predicted positive "
            "probabilities; lower is better, but calibration still requires "
            "separate assessment.",
            "",
            "The precision-recall plot includes the validation positive-class "
            f"prevalence ({prevalence:.4f}) as its no-skill reference. The ROC "
            "and precision-recall plots are ranking views; only the confusion "
            "matrices and threshold metrics use the fixed 0.5 cutoff.",
            "",
            "## Limitations and next experiments",
            "",
            "This benchmark has 15,420 historical records from 1994–1996, a "
            "genuine-to-positive ratio near 15.71:1, no claim amount, and no "
            "linked vehicle images. Its label provenance and decision-time "
            "feature availability are not authoritative. These validation "
            "results do not establish performance on current or Indian insurance "
            "claims.",
            "",
            "Before proceeding, review score distributions, error costs, subgroup "
            "fairness, and temporal drift. Any later calibration or threshold "
            "work must use training/validation data only; preserve the 1996 final "
            "test for a single evaluation after the development decisions are "
            "locked. Do not combine damage/OCR findings with these fraud scores.",
            "",
            "## Generated plots",
            "",
            "Plots are under `plots/`: per-model confusion matrices, combined ROC "
            "and precision-recall curves, the Average Precision comparison, and "
            "validation probability distributions. All are generated from "
            "validation model outputs.",
            "",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")


def run_baselines(
    config_path: str | Path,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Fit configured baselines using train data and evaluate validation only."""
    config = load_config(config_path)
    _validate_run_config(config)
    data_config = config["data"]
    preprocessing_config = load_config(data_config["preprocessing_config"])
    train_path = _validate_development_path(data_config["training_path"])
    validation_path = _validate_development_path(data_config["validation_path"])
    train_features, train_labels, validation_features, validation_labels = (
        load_development_splits(train_path, validation_path, preprocessing_config)
    )

    artifact_dir = Path(config["outputs"]["artifact_dir"])
    report_dir = Path(config["outputs"]["report_dir"])
    _ensure_output_directories(artifact_dir, report_dir, overwrite)

    feature_config = preprocessing_config["features"]
    pipelines = build_baseline_pipelines(
        config["models"],
        int(config["random_seed"]),
        int(config["n_jobs"]),
        feature_config["numeric"],
        feature_config["categorical"],
    )
    threshold = float(config["evaluation"]["threshold"])
    model_results: dict[str, dict[str, Any]] = {}
    transformed_feature_names: list[str] | None = None
    training_split_info = {
        "name": "train",
        "years": sorted(
            pd.read_csv(
                train_path,
                usecols=[preprocessing_config["dataset"]["year_column"]],
            )[preprocessing_config["dataset"]["year_column"]]
            .unique()
            .tolist()
        ),
        "rows": int(len(train_labels)),
        "class_counts": _class_counts(train_labels),
    }
    validation_split_info = {
        "name": "validation",
        "years": sorted(
            pd.read_csv(
                validation_path,
                usecols=[preprocessing_config["dataset"]["year_column"]],
            )[preprocessing_config["dataset"]["year_column"]]
            .unique()
            .tolist()
        ),
        "rows": int(len(validation_labels)),
        "class_counts": _class_counts(validation_labels),
    }
    # This fingerprint is deliberately limited to the training split.
    fingerprint = _dataset_fingerprint(train_path)
    library_versions = _library_versions()

    for slug, specification in pipelines.items():
        pipeline = specification["pipeline"]
        start_time = time.perf_counter()
        pipeline.fit(train_features, train_labels)
        training_duration = time.perf_counter() - start_time

        model_metrics, probabilities = evaluate_estimator(
            pipeline,
            validation_features,
            validation_labels,
            threshold=threshold,
        )
        current_schema = pipeline.named_steps[
            "preprocessing"
        ].get_feature_names_out().tolist()
        if transformed_feature_names is None:
            transformed_feature_names = current_schema
        elif current_schema != transformed_feature_names:
            raise RuntimeError(
                f"Transformed feature schema differs for {specification['display_name']}."
            )

        estimator_parameters = pipeline.named_steps["classifier"].get_params(
            deep=False
        )
        model_results[slug] = {
            "display_name": specification["display_name"],
            "estimator_name": specification["estimator_name"],
            "configured_parameters": specification["configured_parameters"],
            "estimator_parameters": estimator_parameters,
            "pipeline": pipeline,
            "probabilities": probabilities,
            "metrics": model_metrics,
            "training_duration_seconds": float(training_duration),
        }
        metadata = {
            "artifact_status": "experimental_baseline_not_calibrated_production",
            "algorithm_name": specification["display_name"],
            "estimator_name": specification["estimator_name"],
            "model_parameters": estimator_parameters,
            "configured_parameters": specification["configured_parameters"],
            "feature_schema": {
                "input_features": [
                    {"name": name, "dtype": str(train_features[name].dtype)}
                    for name in train_features.columns
                ],
                "transformed_feature_names": current_schema,
            },
            "target_column": preprocessing_config["dataset"]["target_column"],
            "positive_class": 1,
            "threshold": threshold,
            "training_split": training_split_info,
            "validation_split": validation_split_info,
            "dataset_fingerprint": fingerprint,
            "random_seed": int(config["random_seed"]),
            "library_versions": library_versions,
            "training_duration_seconds": float(training_duration),
            "validation_metrics": model_metrics,
            "class_weighting": "not used",
            "resampling": "not used",
            "final_test_accessed": False,
        }
        save_model_artifact(
            slug,
            pipeline,
            metadata,
            artifact_dir,
            overwrite=overwrite,
        )
        print(
            f"{specification['display_name']}: "
            f"validation AP={model_metrics['average_precision']:.4f}; "
            f"fit={training_duration:.2f}s"
        )

    comparison = _comparison_frame(model_results)
    comparison_path = report_dir / "model_comparison.csv"
    comparison.to_csv(comparison_path, index=False)
    plots_dir = report_dir / "plots"
    plot_paths = save_baseline_plots(model_results, validation_labels, plots_dir)
    metrics_report = {
        "experiment_status": "experimental_baseline_not_calibrated_production",
        "validation_only": True,
        "final_test_accessed": False,
        "primary_comparison_metric": "average_precision",
        "threshold": threshold,
        "validation_positive_prevalence": float(validation_labels.mean()),
        "training_split": training_split_info,
        "validation_split": validation_split_info,
        "target_column": preprocessing_config["dataset"]["target_column"],
        "positive_class": 1,
        "dataset_fingerprint": fingerprint,
        "library_versions": library_versions,
        "transformed_feature_count": len(transformed_feature_names or []),
        "models": {
            slug: {
                "display_name": result["display_name"],
                "metrics": result["metrics"],
                "training_duration_seconds": result["training_duration_seconds"],
            }
            for slug, result in model_results.items()
        },
        "plot_files": [str(path) for path in plot_paths],
    }
    metrics_path = report_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics_report, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    report_path = report_dir / "BASELINE_MODEL_REPORT.md"
    _write_baseline_report(
        report_path,
        model_results,
        comparison,
        train_labels,
        validation_labels,
        training_split_info["years"],
        validation_split_info["years"],
        threshold,
        feature_config["primary"],
        int(config["random_seed"]),
    )
    print(f"Comparison table: {comparison_path}")
    print(f"Metrics: {metrics_path}")
    print(f"Plots: {plots_dir}")
    print(f"Model artifacts: {artifact_dir}")
    return metrics_report


def main() -> None:
    """Run configured baselines; --overwrite is required to replace outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/baseline_models.yaml"),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace files from an earlier baseline run after reviewing them.",
    )
    args = parser.parse_args()
    run_baselines(args.config, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
