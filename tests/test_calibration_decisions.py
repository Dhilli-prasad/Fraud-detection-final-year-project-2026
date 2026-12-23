"""Focused tests for calibration, threshold selection, and research prediction."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.calibration.calibration import (
    create_development_subsets,
    fit_frozen_calibrator,
)
from src.calibration.calibration_metrics import (
    evaluate_calibrated_probabilities,
    expected_calibration_error,
)
from src.decision.prediction_service import ClaimPredictionService
from src.decision.risk_tiers import validate_risk_tiers
from src.decision.threshold_selection import build_threshold_grid, threshold_analysis
from src.models.baseline_models import build_model_pipeline
from src.models.model_registry import save_model_artifact
from src.preprocessing.schema_validator import load_config
from src.models.train_calibrators import _load_validation_only


ROOT = Path(__file__).resolve().parents[1]


def _training_data() -> tuple[pd.DataFrame, pd.Series]:
    features = pd.DataFrame(
        {
            "age": [20, 23, 25, 30, 34, 38, 42, 45, 50, 55, 60, 65],
            "vehicle": [
                "sedan",
                "sport",
                "sedan",
                "sport",
                "sedan",
                "sport",
                "sedan",
                "sport",
                "sedan",
                "sport",
                "sedan",
                "sport",
            ],
        }
    )
    labels = pd.Series([0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 1, 1])
    return features, labels


def test_development_subsets_are_stratified_disjoint_and_reproducible() -> None:
    labels = pd.Series([0] * 100 + [1] * 20)
    first = create_development_subsets(labels, random_seed=42)
    second = create_development_subsets(labels, random_seed=42)

    assert {name: len(indices) for name, indices in first.items()} == {
        "calibration_fit": 48,
        "selection": 36,
        "development_evaluation": 36,
    }
    assert all(
        np.array_equal(first[name], second[name])
        for name in first
    )
    assert not (set(first["calibration_fit"]) & set(first["selection"]))
    assert not (set(first["calibration_fit"]) & set(first["development_evaluation"]))
    assert not (set(first["selection"]) & set(first["development_evaluation"]))


@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
def test_calibration_wraps_frozen_pipeline_without_refitting(method: str) -> None:
    features, labels = _training_data()
    model = build_model_pipeline(
        LogisticRegression(max_iter=1000, random_state=42),
        "logistic_regression",
        ["age"],
        ["vehicle"],
    ).fit(features, labels)
    calibration_features = features.copy()
    calibration_labels = labels.copy()
    before = model.predict_proba(calibration_features)

    calibrated = fit_frozen_calibrator(
        model, calibration_features, calibration_labels, method
    )

    np.testing.assert_allclose(
        model.predict_proba(calibration_features), before, rtol=0, atol=1e-12
    )
    probabilities = calibrated.predict_proba(features)
    assert probabilities.shape == (len(features), 2)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()


def test_calibration_metrics_and_equal_width_ece_are_calculated() -> None:
    labels = np.array([0, 1, 1, 0])
    probabilities = np.array([0.1, 0.2, 0.8, 0.9])
    ece, bins = expected_calibration_error(labels, probabilities, n_bins=2)
    metrics, _ = evaluate_calibrated_probabilities(
        labels, probabilities, dummy_probability=0.25, ece_bins=2
    )

    assert ece == pytest.approx(0.35)
    assert [item["sample_count"] for item in bins] == [2, 2]
    assert metrics["brier_score"] == pytest.approx(0.375)
    assert metrics["log_loss"] > 0
    assert metrics["brier_skill_score_vs_dummy"] < 0
    assert metrics["observed_positive_prevalence"] == pytest.approx(0.5)


def test_threshold_grid_includes_low_scores_and_strategy_workload() -> None:
    labels = np.array([0] * 8 + [1] * 2)
    probabilities = np.array([0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1])
    grid = build_threshold_grid(labels, probabilities, grid_points=101)
    table, strategies, costs = threshold_analysis(
        labels,
        probabilities,
        grid_points=101,
        recall_target=0.7,
        precision_target=0.2,
        investigation_budget=0.1,
    )

    assert np.any(grid < 0.1)
    assert 0.5 in grid
    assert strategies["A_default_0_5"]["threshold"] == 0.5
    assert strategies["E_recall_at_least_70_percent"]["recall"] >= 0.7
    assert len(costs) == 4
    assert {"false_positive_rate", "false_negative_rate", "claims_flagged_percent"} <= set(
        table.columns
    )


def test_risk_tiers_require_ordered_populated_rates() -> None:
    labels = np.array([0, 0, 0, 1, 0, 1, 1, 1, 1, 1])
    probabilities = np.array([0.1, 0.2, 0.25, 0.35, 0.4, 0.7, 0.75, 0.8, 0.85, 0.9])
    result, table = validate_risk_tiers(labels, probabilities, 0.3, 0.6)

    assert result["supported"] is True
    assert table["claim_count"].tolist() == [3, 2, 5]
    assert table["observed_positive_rate"].tolist() == [0.0, 0.5, 1.0]
    with pytest.raises(ValueError, match="boundaries"):
        validate_risk_tiers(labels, probabilities, 0.7, 0.6)


def test_holdout_paths_are_rejected_before_file_access(tmp_path: Path) -> None:
    preprocessing = load_config(ROOT / "configs" / "preprocessing.yaml")
    with pytest.raises(ValueError, match="holdout"):
        _load_validation_only(
            tmp_path / "holdout" / "final_test.csv",
            preprocessing,
        )


def test_prediction_service_handles_missing_and_unknown_categories(tmp_path: Path) -> None:
    features, labels = _training_data()
    pipeline = build_model_pipeline(
        LogisticRegression(max_iter=1000, random_state=42),
        "logistic_regression",
        ["age"],
        ["vehicle"],
    ).fit(features, labels)
    calibrated = fit_frozen_calibrator(
        pipeline, features, labels, "sigmoid"
    )
    metadata = {
        "algorithm": "logistic_regression",
        "calibration_method": "sigmoid",
        "model_version": "test",
        "selected_threshold": 0.5,
        "feature_schema": {
            "input_features": ["age", "vehicle"],
            "numeric_features": ["age"],
            "categorical_features": ["vehicle"],
        },
        "risk_tiers": {"supported": False},
    }
    artifact, metadata_path = save_model_artifact(
        "test_calibrated", calibrated, metadata, tmp_path
    )
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    service = ClaimPredictionService(artifact, metadata)

    missing = service.predict({"age": 31})
    assert missing["status"] == "insufficient_information"
    assert missing["calibrated_probability"] is None
    assert missing["missing_feature_warnings"] == ["vehicle"]

    unknown = service.predict({"age": 31, "vehicle": "unknown-category"})
    assert unknown["status"] == "ok"
    assert 0 <= unknown["calibrated_probability"] <= 1
    assert unknown["risk_category"] is None
    assert any("Unseen category" in warning for warning in unknown["missing_feature_warnings"])
    assert "must not automatically approve or reject" in unknown["limitations"][0]

