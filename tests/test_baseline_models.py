"""Tests for baseline training safeguards, evaluation, and local artifacts."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.models.baseline_models import (
    build_baseline_pipelines,
    build_model_pipeline,
)
from src.models.model_evaluation import (
    evaluate_validation_predictions,
    extract_positive_class_probabilities,
)
from src.models.model_registry import load_model_artifact, save_model_artifact
from src.models.train_baselines import (
    _validate_run_config,
    load_development_splits,
)
from src.preprocessing.schema_validator import load_config


ROOT = Path(__file__).resolve().parents[1]


def _small_preprocessing_config() -> dict:
    return {
        "dataset": {"target_column": "FraudFound", "year_column": "Year"},
        "features": {"primary": ["age", "vehicle"]},
        "splits": {"train": [1994], "validation": [1995]},
    }


def _small_training_data() -> tuple[pd.DataFrame, pd.Series]:
    features = pd.DataFrame(
        {
            "age": [20, 25, 30, 45, 50, 55],
            "vehicle": ["sedan", "sport", "sedan", "sport", "sedan", "sport"],
        }
    )
    labels = pd.Series([0, 0, 0, 1, 1, 1], name="FraudFound")
    return features, labels


def test_baseline_pipeline_creation_uses_all_configured_algorithms() -> None:
    preprocessing_config = load_config(ROOT / "configs" / "preprocessing.yaml")
    baseline_config = load_config(ROOT / "configs" / "baseline_models.yaml")

    pipelines = build_baseline_pipelines(
        baseline_config["models"],
        baseline_config["random_seed"],
        baseline_config["n_jobs"],
        preprocessing_config["features"]["numeric"],
        preprocessing_config["features"]["categorical"],
    )

    assert set(pipelines) == {
        "dummy_majority_prior",
        "logistic_regression",
        "random_forest",
        "xgboost",
        "lightgbm",
    }
    assert pipelines["random_forest"]["estimator"].class_weight is None
    assert pipelines["lightgbm"]["estimator"].class_weight is None
    assert pipelines["xgboost"]["estimator"].get_params()["scale_pos_weight"] in (
        None,
        1,
    )


def test_model_training_accepts_valid_synthetic_training_input() -> None:
    features, labels = _small_training_data()
    model = build_model_pipeline(
        LogisticRegression(max_iter=1000, random_state=42),
        "logistic_regression",
        ["age"],
        ["vehicle"],
    )

    fitted = model.fit(features, labels)
    probabilities = extract_positive_class_probabilities(fitted, features)

    assert fitted.named_steps["classifier"].classes_.tolist() == [0, 1]
    assert probabilities.shape == (len(features),)
    assert np.all((probabilities >= 0.0) & (probabilities <= 1.0))


@pytest.mark.parametrize(
    "numeric,categorical",
    [
        (["PolicyNumber"], ["age"]),
        (["age"], ["FraudFound"]),
    ],
)
def test_model_pipeline_rejects_target_and_identifier_features(
    numeric: list[str], categorical: list[str]
) -> None:
    with pytest.raises(ValueError, match="forbidden"):
        build_model_pipeline(
            LogisticRegression(),
            "logistic_regression",
            numeric,
            categorical,
        )


def test_positive_probability_uses_class_label_not_column_position() -> None:
    class ReversedClassEstimator:
        classes_ = np.array([1, 0])

        def predict_proba(self, features):
            return np.tile(np.array([[0.8, 0.2]]), (len(features), 1))

    probabilities = extract_positive_class_probabilities(
        ReversedClassEstimator(), pd.DataFrame({"x": [1, 2]})
    )

    assert probabilities.tolist() == [0.8, 0.8]


def test_probability_extraction_rejects_out_of_range_values() -> None:
    class InvalidProbabilityEstimator:
        classes_ = np.array([0, 1])

        def predict_proba(self, features):
            return np.tile(np.array([[0.2, 1.2]]), (len(features), 1))

    with pytest.raises(ValueError, match="between zero and one"):
        extract_positive_class_probabilities(
            InvalidProbabilityEstimator(), pd.DataFrame({"x": [1]})
        )


def test_validation_metrics_match_expected_binary_results() -> None:
    metrics = evaluate_validation_predictions(
        [0, 0, 1, 1],
        [0.1, 0.6, 0.4, 0.8],
        threshold=0.5,
    )

    assert metrics["accuracy"] == pytest.approx(0.5)
    assert metrics["balanced_accuracy"] == pytest.approx(0.5)
    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["f1"] == pytest.approx(0.5)
    assert metrics["roc_auc"] == pytest.approx(0.75)
    assert metrics["average_precision"] == pytest.approx(5 / 6)
    assert metrics["brier_score"] == pytest.approx(0.1925)
    assert metrics["confusion_matrix"] == [[1, 1], [1, 1]]
    assert metrics["precision_defined"] is True


def test_zero_predicted_positives_are_reported_as_undefined_precision() -> None:
    metrics = evaluate_validation_predictions(
        [0, 1, 0], [0.1, 0.2, 0.3], threshold=0.5
    )

    assert metrics["predicted_positive_count"] == 0
    assert metrics["precision"] == 0.0
    assert metrics["precision_defined"] is False
    assert metrics["recall"] == 0.0
    assert any("mathematically undefined" in note for note in metrics["notes"])


def test_model_pipeline_serializes_and_loads_with_metadata(tmp_path: Path) -> None:
    features, labels = _small_training_data()
    model = build_model_pipeline(
        LogisticRegression(max_iter=1000, random_state=42),
        "logistic_regression",
        ["age"],
        ["vehicle"],
    ).fit(features, labels)
    metadata = {
        "artifact_status": "experimental_baseline_not_calibrated_production",
        "validation_metrics": {"average_precision": 0.8},
    }

    model_path, metadata_path = save_model_artifact(
        "test_logistic", model, metadata, tmp_path
    )
    loaded = load_model_artifact(model_path)
    saved_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    np.testing.assert_allclose(
        loaded.predict_proba(features), model.predict_proba(features)
    )
    assert saved_metadata["artifact_status"].startswith("experimental_baseline")


def test_model_families_produce_consistent_transformed_schemas() -> None:
    features, labels = _small_training_data()
    numeric_features = ["age"]
    categorical_features = ["vehicle"]
    model_schemas = []
    for algorithm, estimator in (
        ("logistic_regression", LogisticRegression(max_iter=1000, random_state=42)),
        ("random_forest", LogisticRegression(max_iter=1000, random_state=42)),
    ):
        model = build_model_pipeline(
            estimator, algorithm, numeric_features, categorical_features
        ).fit(features, labels)
        model_schemas.append(
            model.named_steps["preprocessing"].get_feature_names_out().tolist()
        )

    assert model_schemas[0] == model_schemas[1]


def test_baseline_loader_reads_only_train_and_validation_not_holdout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    train_path = tmp_path / "development" / "train.csv"
    validation_path = tmp_path / "development" / "validation.csv"
    holdout_path = tmp_path / "holdout" / "final_test.csv"
    train_path.parent.mkdir(parents=True)
    validation_path.parent.mkdir(parents=True, exist_ok=True)
    holdout_path.parent.mkdir(parents=True)
    pd.DataFrame(
        {
            "age": [20, 30, 40, 50],
            "vehicle": ["sedan", "sport", "sedan", "sport"],
            "FraudFound": [0, 1, 0, 1],
            "Year": [1994] * 4,
            "PolicyNumber": [1, 2, 3, 4],
        }
    ).to_csv(train_path, index=False)
    pd.DataFrame(
        {
            "age": [25, 35, 45, 55],
            "vehicle": ["sport", "sedan", "sport", "sedan"],
            "FraudFound": [0, 1, 0, 1],
            "Year": [1995] * 4,
            "PolicyNumber": [5, 6, 7, 8],
        }
    ).to_csv(validation_path, index=False)
    pd.DataFrame({"sentinel": ["must not be read"]}).to_csv(
        holdout_path, index=False
    )

    from src.models import train_baselines

    real_read_csv = train_baselines.pd.read_csv
    read_paths: list[Path] = []

    def tracked_read_csv(path, *args, **kwargs):
        read_paths.append(Path(path).resolve())
        return real_read_csv(path, *args, **kwargs)

    monkeypatch.setattr(train_baselines.pd, "read_csv", tracked_read_csv)
    train_x, train_y, validation_x, validation_y = load_development_splits(
        train_path,
        validation_path,
        _small_preprocessing_config(),
    )

    assert read_paths == [train_path.resolve(), validation_path.resolve()]
    assert holdout_path.resolve() not in read_paths
    assert "PolicyNumber" not in train_x.columns
    assert "FraudFound" not in train_x.columns
    assert len(train_y) == len(train_x)
    assert len(validation_y) == len(validation_x)


def test_baseline_config_rejects_any_final_test_path_key() -> None:
    config = {
        "evaluation": {
            "threshold": 0.5,
            "primary_comparison_metric": "average_precision",
        },
        "data": {
            "training_path": "train.csv",
            "validation_path": "validation.csv",
            "final_test_path": "holdout/final_test.csv",
        },
    }

    with pytest.raises(ValueError, match="must not contain"):
        _validate_run_config(config)


def test_holdout_file_cannot_be_used_as_development_input(tmp_path: Path) -> None:
    holdout_path = tmp_path / "holdout" / "final_test.csv"
    holdout_path.parent.mkdir()
    holdout_path.write_text("x\n1\n", encoding="utf-8")

    with pytest.raises(ValueError, match="forbidden"):
        load_development_splits(
            holdout_path,
            tmp_path / "validation.csv",
            _small_preprocessing_config(),
        )
