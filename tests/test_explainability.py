"""Focused tests for Step 9 explanations and frozen-artifact safeguards."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import shap

from src.decision.prediction_service import ClaimPredictionService
from src.explainability.calibrated_explainer import (
    CalibratedProbabilityPredictor,
    MixedTypeIndependentMasker,
    build_calibrated_explainer,
    explain_calibrated_probability,
)
from src.explainability.explanation_service import ClaimExplanationService
from src.explainability.explanation_validator import (
    normalize_scalar_shap_output,
    validate_reconstruction,
)
from src.explainability.feature_mapping import (
    aggregate_signed_contributions,
    rank_mean_absolute_contributions,
)
from src.explainability.local_explanations import (
    build_sensitive_feature_table,
    sample_error_groups,
)
from src.explainability.run_explainability import (
    _load_training_data,
    _safe_data_path,
    _stratified_sample_positions,
)
from src.explainability.tree_explainer import (
    build_tree_explainer,
    explain_raw_margin,
    extract_fitted_xgboost,
    transform_for_tree,
)
from src.models.model_evaluation import extract_positive_class_probabilities


ROOT = Path(__file__).resolve().parents[1]
SELECTED_ARTIFACT = ROOT / "artifacts" / "selected_model" / "provisional_calibrated_model.joblib"
SELECTED_METADATA = ROOT / "artifacts" / "selected_model" / "provisional_calibrated_model.json"
FEATURES = json.loads(SELECTED_METADATA.read_text(encoding="utf-8"))["feature_schema"][
    "input_features"
]


class _ReversedClassEstimator:
    classes_ = np.array([1, 0])

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        return np.tile([0.8, 0.2], (len(features), 1))


class _FakePredictionService:
    features = ["amount", "category"]
    metadata = {
        "algorithm": "test-model",
        "model_version": "test-version",
        "calibration_method": "sigmoid",
        "selected_threshold": 0.0413937886823599,
        "risk_tiers": {"supported": False},
    }

    def predict(self, claim_features: dict[str, object]) -> dict[str, object]:
        return {
            "status": "ok",
            "model_name": "test-model",
            "model_version": "test-version",
            "calibration_method": "sigmoid",
            "calibrated_probability": 0.16,
            "decision_threshold": 0.0413937886823599,
            "review_recommendation": "manual_review_recommended",
            "risk_category": None,
            "missing_feature_warnings": [],
            "limitations": [],
        }


class _FixedExplanation:
    def __call__(self, features: pd.DataFrame, **kwargs: object) -> shap.Explanation:
        return shap.Explanation(
            values=np.array([[0.02, -0.01]]),
            base_values=np.array([0.15]),
            data=features.to_numpy(dtype=object),
            feature_names=list(features.columns),
        )


class _NeverCalledExplanation:
    def __call__(self, *args: object, **kwargs: object) -> None:
        raise AssertionError("Explainer must not run when required input is missing.")


class _ProbabilityModel:
    classes_ = np.array([0, 1])

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        category_effect = features["area"].astype(str).eq("urban").astype(float)
        probability = 1.0 / (
            1.0 + np.exp(-(features["amount"].astype(float) / 10 + category_effect))
        )
        return np.column_stack([1.0 - probability, probability])


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_selected_artifact_is_frozen_and_metadata_excludes_leakage() -> None:
    metadata = json.loads(SELECTED_METADATA.read_text(encoding="utf-8"))
    before_hash = _file_sha256(SELECTED_ARTIFACT)
    model = joblib.load(SELECTED_ARTIFACT)
    frozen = model.calibrated_classifiers_[0].estimator
    assert frozen.__class__.__name__ == "FrozenEstimator"
    assert metadata["algorithm"] == "xgboost"
    assert metadata["calibration_method"] == "sigmoid"
    assert metadata["model_version"] == "step_07_08_provisional"
    assert metadata["risk_tiers"]["supported"] is False
    assert metadata["split_metadata"]["final_test_accessed"] is False
    assert metadata["selected_threshold"] == pytest.approx(
        0.0413937886823599, abs=0.0
    )
    assert not set(FEATURES) & {"FraudFound", "PolicyNumber", "Year"}
    assert _file_sha256(SELECTED_ARTIFACT) == before_hash


def test_positive_probability_uses_class_label_not_column_order() -> None:
    probabilities = extract_positive_class_probabilities(
        _ReversedClassEstimator(),
        pd.DataFrame({"value": [1, 2]}),
        positive_class=1,
    )
    np.testing.assert_array_equal(probabilities, [0.8, 0.8])


def test_training_loader_reads_only_verified_1994_split() -> None:
    config = json.loads(SELECTED_METADATA.read_text(encoding="utf-8"))
    features = config["feature_schema"]["input_features"]
    frame, labels = _load_training_data(
        ROOT
        / "datasets"
        / "processed"
        / "insurance_claims"
        / "splits"
        / "development"
        / "train.csv",
        features,
        "FraudFound",
        "Year",
    )
    assert frame.shape == (6142, 23)
    assert labels.value_counts().to_dict() == {0: 5733, 1: 409}


def test_stratified_background_sample_preserves_training_prevalence() -> None:
    labels = np.r_[np.zeros(5733, dtype=int), np.ones(409, dtype=int)]
    first = _stratified_sample_positions(labels, sample_size=100, seed=42)
    repeated = _stratified_sample_positions(labels, sample_size=100, seed=42)
    np.testing.assert_array_equal(first, repeated)
    assert len(first) == 100
    assert pd.Series(labels[first]).value_counts().to_dict() == {0: 93, 1: 7}


def test_tree_shap_preserves_sparse_xgboost_output_and_additivity() -> None:
    metadata = json.loads(SELECTED_METADATA.read_text(encoding="utf-8"))
    model = joblib.load(SELECTED_ARTIFACT)
    _, preprocessing, classifier = extract_fitted_xgboost(model)
    train_path = (
        ROOT
        / "datasets"
        / "processed"
        / "insurance_claims"
        / "splits"
        / "development"
        / "train.csv"
    )
    validation_path = (
        ROOT
        / "datasets"
        / "processed"
        / "insurance_claims"
        / "splits"
        / "development"
        / "validation.csv"
    )
    background = pd.read_csv(train_path, usecols=FEATURES).sample(
        n=100, random_state=42
    )
    examples = pd.read_csv(validation_path, usecols=FEATURES).iloc[:5]
    transformed_background, names = transform_for_tree(preprocessing, background)
    explainer = build_tree_explainer(classifier, transformed_background, names)
    values, bases, margins, names = explain_raw_margin(
        explainer, classifier, preprocessing, examples
    )
    reconstructed = bases + values.sum(axis=1)
    np.testing.assert_allclose(reconstructed, margins, rtol=0, atol=1e-5)
    grouped = aggregate_signed_contributions(
        values,
        names,
        metadata["feature_schema"]["input_features"],
    )
    categorical = metadata["feature_schema"]["categorical_features"]
    assert grouped[categorical].abs().to_numpy().sum() > 0


def test_holdout_paths_are_rejected_without_opening_them() -> None:
    with pytest.raises(ValueError, match="forbidden"):
        _safe_data_path(
            Path("datasets/processed/insurance_claims/splits/holdout/final_test.csv"),
            "final_test.csv",
        )


def test_transformed_feature_values_group_with_signed_contributions() -> None:
    grouped = aggregate_signed_contributions(
        np.array([[0.2, -0.1, 0.3], [0.1, 0.4, -0.2]]),
        ["Age", "Make_Ford", "Make_Toyota"],
        ["Age", "Make"],
    )
    np.testing.assert_allclose(grouped["Age"], [0.2, 0.1])
    np.testing.assert_allclose(grouped["Make"], [0.2, 0.2])
    ranked = rank_mean_absolute_contributions(grouped)
    assert set(ranked["feature"]) == {"Age", "Make"}
    assert ranked.loc[ranked["feature"] == "Make", "mean_absolute_contribution"].item() == pytest.approx(
        0.2
    )


def test_scalar_output_shape_and_probability_reconstruction_validation() -> None:
    values, bases = normalize_scalar_shap_output(
        np.array([[[0.1], [-0.05]], [[0.02], [0.03]]]),
        np.array([[0.2], [0.1]]),
        row_count=2,
        feature_count=2,
    )
    assert values.shape == (2, 2)
    np.testing.assert_array_equal(bases, [0.2, 0.1])
    passed = validate_reconstruction(
        bases,
        values,
        [0.25, 0.15],
        tolerance=1e-12,
    )
    assert passed["passed"] is True
    failed = validate_reconstruction(
        bases,
        values,
        [0.25, 0.2],
        tolerance=1e-12,
    )
    assert failed["passed"] is False


def test_mixed_masker_preserves_real_categories() -> None:
    background = pd.DataFrame(
        {"amount": [1.0, 3.0], "area": ["urban", "rural"]}
    )
    masker = MixedTypeIndependentMasker(
        background,
        ["amount", "area"],
    )
    masked, = masker(np.array([False, True]), np.array([9.0, "urban"], dtype=object))
    assert masked[:, 1].tolist() == ["urban", "urban"]
    assert masked[:, 0].tolist() == [1.0, 3.0]


def test_permutation_explainer_reconstructs_and_repeats_reproducibly() -> None:
    background = pd.DataFrame(
        {
            "amount": [1.0, 3.0, 4.0, 7.0],
            "area": ["urban", "rural", "urban", "rural"],
        }
    )
    records = pd.DataFrame(
        {"amount": [2.0, 6.0], "area": ["rural", "urban"]}
    )
    predictor = CalibratedProbabilityPredictor(
        _ProbabilityModel(),
        ["amount", "area"],
        ["amount"],
    )
    explainer = build_calibrated_explainer(predictor, background, seed=19)
    first = explain_calibrated_probability(explainer, records, permutation_repeats=2)
    repeated = explain_calibrated_probability(
        build_calibrated_explainer(predictor, background, seed=19),
        records,
        permutation_repeats=2,
    )
    probabilities = predictor.predict(records)
    validation = validate_reconstruction(
        first.base_values,
        first.values,
        probabilities,
        tolerance=1e-12,
    )
    assert validation["passed"] is True
    np.testing.assert_allclose(first.values, repeated.values, rtol=0, atol=1e-12)
    assert np.all((probabilities >= 0) & (probabilities <= 1))


def test_explanation_service_withholds_missing_required_features() -> None:
    service = ClaimExplanationService(
        _FakePredictionService(),
        _NeverCalledExplanation(),
    )
    response = service.explain({"amount": 10.0})
    assert response["status"] == "insufficient_information"
    assert response["missing_features"] == ["category"]
    assert response["feature_contributions"] == []
    assert response["deployment_status"] == "research_only"
    assert response["risk_category"] is None


def test_explanation_service_treats_null_required_value_as_missing() -> None:
    service = ClaimExplanationService(
        _FakePredictionService(),
        _NeverCalledExplanation(),
    )
    response = service.explain({"amount": 10.0, "category": None})
    assert response["status"] == "insufficient_information"
    assert response["missing_features"] == ["category"]


def test_explanation_service_returns_probability_space_contributions() -> None:
    service = ClaimExplanationService(
        _FakePredictionService(),
        _FixedExplanation(),
        reconstruction_tolerance=1e-12,
    )
    response = service.explain({"amount": 10.0, "category": "urban"})
    assert response["status"] == "ok"
    assert response["explained_output"].endswith("probability")
    assert response["explanation_units"] == "calibrated probability on a 0-to-1 scale"
    assert response["explanation_valid"] is True
    assert response["risk_category"] is None
    assert response["deployment_status"] == "research_only"
    assert response["review_recommendation"] == "manual_review_recommended"
    assert "not proof of fraud" in response["explanation_text"]["warning"]


def test_error_group_sampling_is_reproducible() -> None:
    labels = pd.Series([1, 0, 0, 1, 0, 1, 0, 0])
    probabilities = np.array([0.8, 0.7, 0.2, 0.3, 0.6, 0.9, 0.1, 0.8])
    first = sample_error_groups(labels, probabilities, 0.5, 2, seed=7)
    second = sample_error_groups(labels, probabilities, 0.5, 2, seed=7)
    for group in first:
        np.testing.assert_array_equal(first[group], second[group])


def test_sensitive_feature_table_keeps_age_bracket_categories() -> None:
    raw = pd.DataFrame(
        {
            "Age": [25, 45, 70],
            "AgeOfPolicyHolder": ["21 to 25", "41 to 50", "over 65"],
            "Sex": ["Female", "Male", "Female"],
            "MaritalStatus": ["Single", "Married", "Widow"],
            "AccidentArea": ["Urban", "Rural", "Urban"],
        }
    )
    contributions = pd.DataFrame(
        {
            "Age": [0.01, -0.02, 0.03],
            "AgeOfPolicyHolder": [0.02, 0.01, -0.01],
            "Sex": [0.001, -0.002, 0.003],
            "MaritalStatus": [0.0, 0.001, -0.001],
            "AccidentArea": [-0.001, 0.002, -0.003],
        }
    )
    result = build_sensitive_feature_table(raw, contributions)
    age_brackets = result.loc[
        result["feature"] == "AgeOfPolicyHolder", "category_or_scope"
    ].tolist()
    assert set(age_brackets) == {"21 to 25", "41 to 50", "over 65"}


def test_actual_prediction_service_handles_unknown_categories() -> None:
    metadata = json.loads(SELECTED_METADATA.read_text(encoding="utf-8"))
    service = ClaimPredictionService(SELECTED_ARTIFACT, metadata)
    features = pd.read_csv(
        ROOT
        / "datasets"
        / "processed"
        / "insurance_claims"
        / "splits"
        / "development"
        / "validation.csv",
        usecols=FEATURES,
        nrows=1,
    ).iloc[0].to_dict()
    features["Make"] = "Unseen-Research-Test-Category"
    response = service.predict(features)
    assert response["status"] == "ok"
    assert 0.0 <= response["calibrated_probability"] <= 1.0
    assert any("Unseen category" in note for note in response["missing_feature_warnings"])
