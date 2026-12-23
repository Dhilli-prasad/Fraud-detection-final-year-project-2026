"""Tests for train-only weighting, SMOTENC, and random undersampling."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from src.models.compare_experiments import _json_safe, _metric_delta
from src.models.imbalance_strategies import (
    ValidatedSMOTENC,
    build_sampling_pipeline,
    build_weighted_estimator,
    fitted_sampling_summary,
    training_class_weights,
)
from src.models.model_registry import load_model_artifact, save_model_artifact
from src.models.train_imbalance_experiments import _validate_config
from src.preprocessing.schema_validator import load_config


ROOT = Path(__file__).resolve().parents[1]
NUMERIC = ["Age", "Deductible"]
CATEGORICAL = ["Make", "VehicleCategory"]


def test_metadata_serialization_converts_estimator_nan_sentinel() -> None:
    assert _json_safe({"missing": np.nan}) == {"missing": "nan"}


def test_precision_delta_is_undefined_when_baseline_predicted_no_positives() -> None:
    baseline = {"precision": 0.0, "precision_defined": False}
    variant = {"precision": 0.1, "precision_defined": True}

    assert _metric_delta("precision", variant, baseline) is None


def _mixed_training_data() -> tuple[pd.DataFrame, pd.Series]:
    majority = 60
    minority = 12
    row_count = majority + minority
    features = pd.DataFrame(
        {
            "Age": [20 + index % 40 for index in range(row_count)],
            "Deductible": [100 + (index % 5) * 50 for index in range(row_count)],
            "Make": [["A", "B", "C"][index % 3] for index in range(row_count)],
            "VehicleCategory": [
                ["Sedan", "Sport"][index % 2] for index in range(row_count)
            ],
        }
    )
    labels = pd.Series(
        [0] * majority + [1] * minority,
        name="FraudFound",
    )
    return features, labels


def _sampling_pipeline(strategy: str, seed: int = 42):
    return build_sampling_pipeline(
        LogisticRegression(max_iter=500, random_state=seed),
        algorithm="logistic_regression",
        strategy=strategy,
        numeric_features=NUMERIC,
        categorical_features=CATEGORICAL,
        sampling_ratio=0.5,
        random_seed=seed,
    )


def test_training_weights_use_training_class_counts_only() -> None:
    training_labels = np.array([0] * 10 + [1] * 3)
    weights = training_class_weights(training_labels)

    assert weights["training_class_counts"] == {"0": 10, "1": 3}
    assert weights["balanced_class_weights"]["0"] == pytest.approx(13 / 20)
    assert weights["balanced_class_weights"]["1"] == pytest.approx(13 / 6)
    assert weights["positive_to_negative_weight_ratio"] == pytest.approx(10 / 3)


def test_algorithm_specific_weighting_uses_one_mechanism() -> None:
    labels = np.array([0] * 10 + [1] * 3)
    estimators = {
        "logistic_regression": LogisticRegression(),
        "random_forest": RandomForestClassifier(),
        "xgboost": XGBClassifier(),
        "lightgbm": LGBMClassifier(),
    }

    weighted = {
        algorithm: build_weighted_estimator(estimator, algorithm, labels)
        for algorithm, estimator in estimators.items()
    }

    assert weighted["logistic_regression"][0].class_weight == "balanced"
    assert weighted["random_forest"][0].class_weight == "balanced"
    assert weighted["xgboost"][0].get_params()["scale_pos_weight"] == pytest.approx(
        10 / 3
    )
    lightgbm_parameters = weighted["lightgbm"][0].get_params(deep=False)
    assert lightgbm_parameters["scale_pos_weight"] == pytest.approx(10 / 3)
    assert lightgbm_parameters["class_weight"] is None
    assert lightgbm_parameters.get("is_unbalance", False) is False


@pytest.mark.parametrize(
    ("strategy", "expected_counts"),
    [
        ("smotenc", {"0": 60, "1": 30}),
        ("random_undersampling", {"0": 24, "1": 12}),
    ],
)
def test_sampling_ratios_are_applied_to_training_only(
    strategy: str,
    expected_counts: dict[str, int],
) -> None:
    features, labels = _mixed_training_data()
    validation_features = features.iloc[:6].copy(deep=True)
    validation_labels = labels.iloc[:6].copy(deep=True)
    original_validation_features = validation_features.copy(deep=True)
    original_validation_labels = validation_labels.copy(deep=True)
    pipeline = _sampling_pipeline(strategy)

    pipeline.fit(features, labels)
    summary = fitted_sampling_summary(pipeline)
    probabilities = pipeline.predict_proba(validation_features)

    assert summary["original_class_counts"] == {"0": 60, "1": 12}
    assert summary["resampled_class_counts"] == expected_counts
    assert summary["fit_resample_calls"] == 1
    assert probabilities.shape == (len(validation_features), 2)
    assert pipeline.named_steps["sampler"].fit_resample_calls_ == 1
    pd.testing.assert_frame_equal(validation_features, original_validation_features)
    pd.testing.assert_series_equal(validation_labels, original_validation_labels)
    if strategy == "smotenc":
        assert summary["categorical_values_validated"] is True
        assert summary["synthetic_sample_count"] == 18
    else:
        assert summary["removed_sample_count"] == 36


def test_smotenc_accepts_missing_values_after_pipeline_imputation() -> None:
    features, labels = _mixed_training_data()
    features.loc[0, "Age"] = np.nan
    features.loc[1, "Make"] = None
    pipeline = _sampling_pipeline("smotenc")

    pipeline.fit(features, labels)

    sampler = pipeline.named_steps["sampler"]
    assert isinstance(sampler, ValidatedSMOTENC)
    assert sampler.categorical_values_validated_ is True
    assert pipeline.predict_proba(features.iloc[:4]).shape == (4, 2)


def test_resampling_is_reproducible_for_a_fixed_seed() -> None:
    features, labels = _mixed_training_data()
    first = _sampling_pipeline("smotenc", seed=17).fit(features, labels)
    second = _sampling_pipeline("smotenc", seed=17).fit(features, labels)

    np.testing.assert_allclose(
        first.predict_proba(features),
        second.predict_proba(features),
        rtol=0.0,
        atol=1e-12,
    )


@pytest.mark.parametrize("forbidden", ["PolicyNumber", "FraudFound", "Year"])
def test_sampling_pipeline_rejects_target_and_forbidden_features(
    forbidden: str,
) -> None:
    with pytest.raises(ValueError, match="Forbidden"):
        build_sampling_pipeline(
            LogisticRegression(),
            algorithm="logistic_regression",
            strategy="smotenc",
            numeric_features=[forbidden],
            categorical_features=["Make"],
            sampling_ratio=0.5,
            random_seed=42,
        )


def test_sampling_pipeline_serializes_and_keeps_prediction_schema(
    tmp_path: Path,
) -> None:
    features, labels = _mixed_training_data()
    pipeline = _sampling_pipeline("random_undersampling").fit(features, labels)
    expected = pipeline.predict_proba(features.iloc[:8])
    model_path, metadata_path = save_model_artifact(
        "undersampled_logistic",
        pipeline,
        {"strategy": "random_undersampling", "training_rows": len(labels)},
        tmp_path,
    )

    loaded = load_model_artifact(model_path)
    actual = loaded.predict_proba(features.iloc[:8])

    assert metadata_path.is_file()
    assert actual.shape == (8, 2)
    np.testing.assert_allclose(actual, expected)


def test_experiment_config_rejects_a_final_test_path() -> None:
    experiment_config = load_config(ROOT / "configs" / "imbalance_experiments.yaml")
    baseline_config = load_config(ROOT / "configs" / "baseline_models.yaml")
    baseline_config["data"]["final_test_path"] = "splits/holdout/final_test.csv"

    with pytest.raises(ValueError, match="test paths"):
        _validate_config(experiment_config, baseline_config)
