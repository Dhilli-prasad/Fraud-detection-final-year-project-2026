"""Construct reproducible baseline estimators and complete model pipelines."""

from __future__ import annotations

from typing import Any, Sequence

from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from src.preprocessing.preprocessing_pipeline import build_preprocessing_pipeline


_WEIGHTING_KEYS = {"class_weight", "scale_pos_weight", "is_unbalance"}


def build_estimators(
    model_config: dict[str, Any],
    random_seed: int,
    n_jobs: int,
) -> dict[str, dict[str, Any]]:
    """Create the configured baseline estimators without imbalance weighting."""
    constructors = {
        "dummy": DummyClassifier,
        "logistic_regression": LogisticRegression,
        "random_forest": RandomForestClassifier,
        "xgboost": XGBClassifier,
        "lightgbm": LGBMClassifier,
    }
    built: dict[str, dict[str, Any]] = {}
    for slug, specification in model_config.items():
        estimator_name = specification["estimator"]
        if estimator_name not in constructors:
            raise ValueError(f"Unsupported baseline estimator: {estimator_name}")
        parameters = dict(specification.get("parameters", {}))
        prohibited_weights = {
            key: parameters[key]
            for key in _WEIGHTING_KEYS
            if key in parameters and parameters[key] not in (None, False, 1)
        }
        if prohibited_weights:
            raise ValueError(
                f"Class weighting is disabled in this baseline: {prohibited_weights}"
            )
        if estimator_name != "dummy":
            parameters["random_state"] = random_seed
        if estimator_name in {"random_forest", "xgboost", "lightgbm"}:
            parameters["n_jobs"] = n_jobs
        if estimator_name == "dummy":
            parameters["random_state"] = random_seed

        estimator = constructors[estimator_name](**parameters)
        built[slug] = {
            "display_name": specification["display_name"],
            "estimator_name": estimator_name,
            "preprocessing_algorithm": specification["preprocessing_algorithm"],
            "estimator": estimator,
            "configured_parameters": parameters,
        }
    if not built:
        raise ValueError("At least one baseline estimator must be configured.")
    return built


def build_model_pipeline(
    estimator: Any,
    preprocessing_algorithm: str,
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
) -> Pipeline:
    """Combine the approved Step 4 transformer and an estimator in one pipeline."""
    preprocessing = build_preprocessing_pipeline(
        numeric_features,
        categorical_features,
        preprocessing_algorithm,
    )
    return Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            ("classifier", estimator),
        ]
    )


def build_baseline_pipelines(
    model_config: dict[str, Any],
    random_seed: int,
    n_jobs: int,
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Build all configured estimator/preprocessor pipelines for training."""
    estimators = build_estimators(model_config, random_seed, n_jobs)
    return {
        slug: {
            **details,
            "pipeline": build_model_pipeline(
                details["estimator"],
                details["preprocessing_algorithm"],
                numeric_features,
                categorical_features,
            ),
        }
        for slug, details in estimators.items()
    }
