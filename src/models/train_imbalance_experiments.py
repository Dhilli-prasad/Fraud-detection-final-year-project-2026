"""Fit class-weighted and resampled models using training data only."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.base import clone

from src.models.baseline_models import build_model_pipeline
from src.models.compare_experiments import write_experiment_outputs
from src.models.imbalance_strategies import (
    build_sampling_pipeline,
    build_weighted_estimator,
    fitted_sampling_summary,
    training_class_weights,
)
from src.models.model_evaluation import evaluate_estimator
from src.models.model_registry import load_model_artifact, save_model_artifact
from src.models.train_baselines import load_development_splits
from src.preprocessing.schema_validator import load_config


_CLASSIFIERS = (
    "logistic_regression",
    "random_forest",
    "xgboost",
    "lightgbm",
)
_DELTA_VERIFICATION_METRICS = (
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "average_precision",
    "brier_score",
)


def _validate_config(
    experiment_config: dict[str, Any],
    baseline_config: dict[str, Any],
) -> None:
    experiment = experiment_config["experiment"]
    if float(experiment["sampling_ratio"]) != 0.5:
        raise ValueError("The predeclared sampling ratio must remain 0.5.")
    if float(experiment["threshold"]) != 0.5:
        raise ValueError("Classification threshold must remain fixed at 0.5.")
    if experiment["primary_comparison_metric"] != "average_precision":
        raise ValueError("Average Precision must remain the primary comparison metric.")
    if set(baseline_config["models"]) != {
        "dummy_majority_prior",
        *_CLASSIFIERS,
    }:
        raise ValueError(
            "The Step 5 baseline config must contain its four classifiers and dummy."
        )
    data_config = baseline_config["data"]
    forbidden_keys = [
        key
        for key in data_config
        if "test" in key.casefold() or "holdout" in key.casefold()
    ]
    if forbidden_keys:
        raise ValueError(
            f"Development configuration must not contain test paths: {forbidden_keys}"
        )


def _ensure_output_directories(
    artifact_dir: str | Path,
    report_dir: str | Path,
    overwrite: bool,
) -> None:
    for directory in (Path(artifact_dir), Path(report_dir)):
        if directory.exists() and any(directory.iterdir()) and not overwrite:
            raise FileExistsError(
                f"Output directory is not empty: {directory}. "
                "Inspect it or rerun with --overwrite."
            )
        directory.mkdir(parents=True, exist_ok=True)


def _sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _library_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": version("numpy"),
        "pandas": version("pandas"),
        "scikit-learn": version("scikit-learn"),
        "imbalanced-learn": version("imbalanced-learn"),
        "xgboost": version("xgboost"),
        "lightgbm": version("lightgbm"),
        "joblib": version("joblib"),
    }


def _augment_validation_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    matrix = np.asarray(metrics["confusion_matrix"], dtype=int)
    if matrix.shape != (2, 2):
        raise ValueError("Expected a binary 2x2 confusion matrix.")
    augmented = dict(metrics)
    augmented["actual_positive_detected"] = int(matrix[1, 1])
    augmented["false_positive_count"] = int(matrix[0, 1])
    return augmented


def _verify_baseline_metrics(
    computed_metrics: dict[str, Any],
    saved_metrics: dict[str, Any],
    model_id: str,
) -> None:
    for metric in _DELTA_VERIFICATION_METRICS:
        if not np.isclose(
            computed_metrics[metric],
            saved_metrics[metric],
            rtol=0.0,
            atol=1e-12,
        ):
            raise ValueError(
                f"Loaded Step 5 artifact {model_id!r} does not reproduce its "
                f"saved validation {metric}: {computed_metrics[metric]} vs "
                f"{saved_metrics[metric]}."
            )
    if computed_metrics["confusion_matrix"] != saved_metrics["confusion_matrix"]:
        raise ValueError(
            f"Loaded Step 5 artifact {model_id!r} does not reproduce its "
            "saved validation confusion matrix."
        )


def _feature_schema(
    pipeline: Any,
    input_features: list[str],
    numeric_features: list[str],
    categorical_features: list[str],
    strategy: str,
) -> dict[str, Any]:
    if strategy in {"smotenc", "random_undersampling"}:
        transformer = pipeline.named_steps["post_sampler"]
    else:
        transformer = pipeline.named_steps["preprocessing"].named_steps[
            "preprocessor"
        ]
    return {
        "input_features": input_features,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "transformed_feature_names": transformer.get_feature_names_out().tolist(),
    }


def _make_result(
    *,
    model_id: str,
    algorithm: str,
    algorithm_name: str,
    strategy: str,
    strategy_name: str,
    pipeline: Any,
    validation_features: Any,
    validation_labels: Any,
    training_duration: float,
    training_counts_before: dict[str, int],
    training_counts_after: dict[str, int],
    threshold: float,
    strategy_parameters: dict[str, Any] | None = None,
    weighting: dict[str, Any] | None = None,
    sampling_ratio: float | None = None,
) -> dict[str, Any]:
    raw_metrics, probabilities = evaluate_estimator(
        pipeline,
        validation_features,
        validation_labels,
        threshold=threshold,
    )
    return {
        "model_id": model_id,
        "display_name": f"{algorithm_name} — {strategy_name}",
        "algorithm": algorithm,
        "algorithm_name": algorithm_name,
        "strategy": strategy,
        "strategy_name": strategy_name,
        "pipeline": pipeline,
        "metrics": _augment_validation_metrics(raw_metrics),
        "probabilities": probabilities,
        "training_duration_seconds": float(training_duration),
        "training_class_counts_before": dict(training_counts_before),
        "training_class_counts_after": dict(training_counts_after),
        "strategy_parameters": strategy_parameters or {},
        "weighting": weighting,
        "sampling_ratio": sampling_ratio,
    }


def run_imbalance_experiments(
    config_path: str | Path = "configs/imbalance_experiments.yaml",
    overwrite: bool = False,
) -> dict[str, Any]:
    """Train 12 strategy variants, reuse four baselines, and compare on validation."""
    experiment_config = load_config(config_path)
    workspace = Path.cwd()
    baseline_config_path = workspace / experiment_config["baseline_config_path"]
    baseline_config = load_config(baseline_config_path)
    _validate_config(experiment_config, baseline_config)

    preprocessing_config = load_config(
        workspace / baseline_config["data"]["preprocessing_config"]
    )
    training_path = workspace / baseline_config["data"]["training_path"]
    validation_path = workspace / baseline_config["data"]["validation_path"]
    training_features, training_labels, validation_features, validation_labels = (
        load_development_splits(
            training_path,
            validation_path,
            preprocessing_config,
        )
    )
    target_column = preprocessing_config["dataset"]["target_column"]
    feature_config = preprocessing_config["features"]
    input_features = list(feature_config["primary"])
    numeric_features = list(feature_config["numeric"])
    categorical_features = list(feature_config["categorical"])
    if list(training_features.columns) != input_features:
        raise ValueError("Loaded training features differ from the approved allowlist.")
    if list(validation_features.columns) != input_features:
        raise ValueError("Loaded validation features differ from the approved allowlist.")
    if target_column in input_features or "PolicyNumber" in input_features:
        raise ValueError("Target and identifier columns cannot be model features.")

    training_counts = training_class_weights(training_labels)[
        "training_class_counts"
    ]
    experiment = experiment_config["experiment"]
    threshold = float(experiment["threshold"])
    sampling_ratio = float(experiment["sampling_ratio"])
    random_seed = int(baseline_config["random_seed"])
    artifact_dir = workspace / experiment_config["outputs"]["artifact_dir"]
    report_dir = workspace / experiment_config["outputs"]["report_dir"]
    _ensure_output_directories(artifact_dir, report_dir, overwrite)

    baseline_artifact_dir = workspace / experiment_config["baseline_artifact_dir"]
    baseline_metrics_path = workspace / experiment_config["baseline_metrics_path"]
    saved_baseline_metrics = json.loads(
        baseline_metrics_path.read_text(encoding="utf-8")
    )
    if saved_baseline_metrics.get("final_test_accessed") is not False:
        raise ValueError("Step 5 metrics do not certify validation-only evaluation.")

    model_results: dict[str, dict[str, Any]] = {}
    loaded_baselines: dict[str, Any] = {}
    model_specs = baseline_config["models"]
    dummy_pipeline = load_model_artifact(
        baseline_artifact_dir / "dummy_majority_prior.joblib"
    )
    dummy_metrics, _ = evaluate_estimator(
        dummy_pipeline,
        validation_features,
        validation_labels,
        threshold=threshold,
    )
    dummy_metrics = _augment_validation_metrics(dummy_metrics)
    _verify_baseline_metrics(
        dummy_metrics,
        saved_baseline_metrics["models"]["dummy_majority_prior"]["metrics"],
        "dummy_majority_prior",
    )
    model_results["dummy_majority_prior__dummy"] = _make_result(
        model_id="dummy_majority_prior__dummy",
        algorithm="dummy",
        algorithm_name=model_specs["dummy_majority_prior"]["display_name"],
        strategy="dummy",
        strategy_name="Dummy reference",
        pipeline=dummy_pipeline,
        validation_features=validation_features,
        validation_labels=validation_labels,
        training_duration=saved_baseline_metrics["models"][
            "dummy_majority_prior"
        ]["training_duration_seconds"],
        training_counts_before=training_counts,
        training_counts_after=training_counts,
        threshold=threshold,
        strategy_parameters=model_specs["dummy_majority_prior"]["parameters"],
    )
    model_results["dummy_majority_prior__dummy"]["artifact_path"] = str(
        (baseline_artifact_dir / "dummy_majority_prior.joblib").relative_to(workspace)
    )

    for algorithm in _CLASSIFIERS:
        spec = model_specs[algorithm]
        artifact_path = baseline_artifact_dir / f"{algorithm}.joblib"
        pipeline = load_model_artifact(artifact_path)
        loaded_baselines[algorithm] = pipeline
        raw_metrics, _ = evaluate_estimator(
            pipeline,
            validation_features,
            validation_labels,
            threshold=threshold,
        )
        raw_metrics = _augment_validation_metrics(raw_metrics)
        saved_model_metrics = saved_baseline_metrics["models"][algorithm]["metrics"]
        _verify_baseline_metrics(raw_metrics, saved_model_metrics, algorithm)
        model_results[f"{algorithm}__unweighted"] = _make_result(
            model_id=f"{algorithm}__unweighted",
            algorithm=algorithm,
            algorithm_name=spec["display_name"],
            strategy="unweighted",
            strategy_name="Unweighted baseline",
            pipeline=pipeline,
            validation_features=validation_features,
            validation_labels=validation_labels,
            training_duration=saved_baseline_metrics["models"][algorithm][
                "training_duration_seconds"
            ],
            training_counts_before=training_counts,
            training_counts_after=training_counts,
            threshold=threshold,
            strategy_parameters=spec["parameters"],
        )

    for algorithm in _CLASSIFIERS:
        spec = model_specs[algorithm]
        baseline_estimator = loaded_baselines[algorithm].named_steps["classifier"]
        estimator, weight_details = build_weighted_estimator(
            baseline_estimator,
            algorithm,
            training_labels,
        )
        pipeline = build_model_pipeline(
            estimator,
            spec["preprocessing_algorithm"],
            numeric_features,
            categorical_features,
        )
        started = time.perf_counter()
        pipeline.fit(training_features, training_labels)
        duration = time.perf_counter() - started
        model_results[f"{algorithm}__class_weight"] = _make_result(
            model_id=f"{algorithm}__class_weight",
            algorithm=algorithm,
            algorithm_name=spec["display_name"],
            strategy="class_weight",
            strategy_name="Class weighting",
            pipeline=pipeline,
            validation_features=validation_features,
            validation_labels=validation_labels,
            training_duration=duration,
            training_counts_before=training_counts,
            training_counts_after=training_counts,
            threshold=threshold,
            weighting=weight_details["weighting"],
            strategy_parameters=pipeline.named_steps[
                "classifier"
            ].get_params(deep=False),
        )

    for strategy, strategy_name in (
        ("smotenc", "SMOTENC"),
        ("random_undersampling", "Random undersampling"),
    ):
        for algorithm in _CLASSIFIERS:
            spec = model_specs[algorithm]
            estimator = clone(
                loaded_baselines[algorithm].named_steps["classifier"]
            )
            pipeline = build_sampling_pipeline(
                estimator=estimator,
                algorithm=algorithm,
                strategy=strategy,
                numeric_features=numeric_features,
                categorical_features=categorical_features,
                sampling_ratio=sampling_ratio,
                random_seed=random_seed,
                smotenc_k_neighbors=int(experiment["smotenc_k_neighbors"]),
            )
            started = time.perf_counter()
            pipeline.fit(training_features, training_labels)
            duration = time.perf_counter() - started
            sampling_summary = fitted_sampling_summary(pipeline)
            model_id = f"{algorithm}__{strategy}"
            model_result = _make_result(
                model_id=model_id,
                algorithm=algorithm,
                algorithm_name=spec["display_name"],
                strategy=strategy,
                strategy_name=strategy_name,
                pipeline=pipeline,
                validation_features=validation_features,
                validation_labels=validation_labels,
                training_duration=duration,
                training_counts_before=training_counts,
                training_counts_after=sampling_summary[
                    "resampled_class_counts"
                ],
                threshold=threshold,
                sampling_ratio=sampling_ratio,
                strategy_parameters={
                    "sampling_ratio": sampling_ratio,
                    "random_seed": random_seed,
                    **(
                        {"k_neighbors": int(experiment["smotenc_k_neighbors"])}
                        if strategy == "smotenc"
                        else {
                            "removed_sample_count": sampling_summary[
                                "removed_sample_count"
                            ]
                        }
                    ),
                    "sampler_summary": sampling_summary,
                },
            )
            model_result["weighting"] = None
            feature_schema = _feature_schema(
                pipeline,
                input_features,
                numeric_features,
                categorical_features,
                strategy,
            )
            metadata = {
                "experiment_status": (
                    "experimental_imbalance_not_calibrated_production"
                ),
                "algorithm": algorithm,
                "strategy": strategy,
                "sampling_ratio": sampling_ratio,
                "training_class_counts_before": training_counts,
                "training_class_counts_after": sampling_summary[
                    "resampled_class_counts"
                ],
                "training_split": {
                    "name": "train",
                    "years": list(
                        baseline_config["data"].get("training_years", [1994])
                    ),
                    "rows": int(len(training_labels)),
                    "class_counts": training_counts,
                },
                "sampler_summary": sampling_summary,
                "feature_schema": feature_schema,
                "dataset_fingerprint": {
                    "scope": "training_split_file",
                    "algorithm": "sha256",
                    "value": _sha256_file(training_path),
                },
                "random_seed": random_seed,
                "hyperparameters": pipeline.named_steps[
                    "classifier"
                ].get_params(deep=False),
                "library_versions": _library_versions(),
                "training_duration_seconds": duration,
                "validation_split": {
                    "name": "validation",
                    "years": list(
                        baseline_config["data"].get("validation_years", [1995])
                    ),
                    "rows": int(len(validation_labels)),
                    "class_counts": {
                        "0": int((validation_labels == 0).sum()),
                        "1": int((validation_labels == 1).sum()),
                    },
                },
                "target_column": target_column,
                "positive_class": 1,
                "threshold": threshold,
                "validation_metrics": model_result["metrics"],
            }
            model_path, _ = save_model_artifact(
                model_id,
                pipeline,
                metadata,
                artifact_dir,
                overwrite=overwrite,
            )
            model_result["artifact_path"] = str(model_path.relative_to(workspace))
            model_result["feature_schema"] = feature_schema
            model_results[model_id] = model_result

    for algorithm in _CLASSIFIERS:
        result = model_results[f"{algorithm}__class_weight"]
        spec = model_specs[algorithm]
        result["artifact_path"] = str(
            (artifact_dir / f"{algorithm}__class_weight.joblib").relative_to(workspace)
        )
        metadata = {
            "experiment_status": "experimental_imbalance_not_calibrated_production",
            "algorithm": algorithm,
            "strategy": "class_weight",
            "sampling_ratio": None,
            "weighting": result["weighting"],
            "training_class_counts_before": training_counts,
            "training_class_counts_after": training_counts,
            "training_split": {
                "name": "train",
                "years": list(baseline_config["data"].get("training_years", [1994])),
                "rows": int(len(training_labels)),
                "class_counts": training_counts,
            },
            "feature_schema": _feature_schema(
                result["pipeline"],
                input_features,
                numeric_features,
                categorical_features,
                "class_weight",
            ),
            "dataset_fingerprint": {
                "scope": "training_split_file",
                "algorithm": "sha256",
                "value": _sha256_file(training_path),
            },
            "random_seed": random_seed,
            "hyperparameters": result["pipeline"].named_steps[
                "classifier"
            ].get_params(deep=False),
            "library_versions": _library_versions(),
            "training_duration_seconds": result["training_duration_seconds"],
            "validation_split": {
                "name": "validation",
                "years": list(
                    baseline_config["data"].get("validation_years", [1995])
                ),
                "rows": int(len(validation_labels)),
                "class_counts": {
                    "0": int((validation_labels == 0).sum()),
                    "1": int((validation_labels == 1).sum()),
                },
            },
            "target_column": target_column,
            "positive_class": 1,
            "threshold": threshold,
            "validation_metrics": result["metrics"],
        }
        save_model_artifact(
            f"{algorithm}__class_weight",
            result["pipeline"],
            metadata,
            artifact_dir,
            overwrite=overwrite,
        )

    for algorithm in _CLASSIFIERS:
        result = model_results[f"{algorithm}__unweighted"]
        result["artifact_path"] = str(
            (baseline_artifact_dir / f"{algorithm}.joblib").relative_to(workspace)
        )

    experiment_metadata = {
        "random_seed": random_seed,
        "sampling_ratio": sampling_ratio,
        "training_split": {
            "name": "train",
            "years": list(baseline_config["data"].get("training_years", [1994])),
            "rows": int(len(training_labels)),
            "class_counts": training_counts,
        },
        "validation_split": {
            "name": "validation",
            "years": list(baseline_config["data"].get("validation_years", [1995])),
            "rows": int(len(validation_labels)),
            "class_counts": {
                "0": int((validation_labels == 0).sum()),
                "1": int((validation_labels == 1).sum()),
            },
        },
        "target_column": target_column,
        "positive_class": 1,
        "feature_schema": {
            "input_features": input_features,
            "numeric_features": numeric_features,
            "categorical_features": categorical_features,
        },
        "dataset_fingerprint": {
            "scope": "training_split_file",
            "algorithm": "sha256",
            "value": _sha256_file(training_path),
        },
        "library_versions": _library_versions(),
        "baseline_artifact_dir": str(
            experiment_config["baseline_artifact_dir"]
        ),
    }
    comparison = write_experiment_outputs(
        model_results,
        validation_labels,
        experiment_metadata,
        report_dir,
    )
    return {
        "comparison": comparison,
        "model_results": model_results,
        "artifact_dir": artifact_dir,
        "report_dir": report_dir,
        "training_features": training_features,
        "training_labels": training_labels,
        "validation_features": validation_features,
        "validation_labels": validation_labels,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run train-only class weighting and resampling comparisons."
    )
    parser.add_argument(
        "--config",
        default="configs/imbalance_experiments.yaml",
        help="Path to the imbalance experiment YAML configuration.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace outputs under artifacts/imbalance_experiments and reports/imbalance_experiments.",
    )
    args = parser.parse_args()
    result = run_imbalance_experiments(args.config, overwrite=args.overwrite)
    print("Completed 16 classifier configurations plus the Dummy reference.")
    print(f"Comparison CSV: {result['report_dir'] / 'experiment_comparison.csv'}")
    print(f"Metrics JSON: {result['report_dir'] / 'metrics.json'}")
    print(f"Artifacts: {result['artifact_dir']}")


if __name__ == "__main__":
    main()
