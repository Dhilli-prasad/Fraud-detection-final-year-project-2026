"""Structured tabular prediction service for research-only model artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.models.model_evaluation import extract_positive_class_probabilities
from src.models.model_registry import load_model_artifact


_DISCLAIMER = (
    "Research risk estimate only. A model score is not proof of fraud and must "
    "not automatically approve or reject an insurance claim."
)


class ClaimPredictionService:
    """Validate a structured claim record and return a cautious risk response."""

    def __init__(
        self,
        artifact_path: str | Path,
        metadata: dict[str, Any],
    ) -> None:
        self.model = load_model_artifact(artifact_path)
        self.metadata = metadata
        self.features = list(metadata["feature_schema"]["input_features"])
        self.categorical_features = list(
            metadata["feature_schema"]["categorical_features"]
        )

    def predict(self, claim_features: dict[str, Any]) -> dict[str, Any]:
        """Return calibrated probability, review status, and explicit warnings."""
        if not isinstance(claim_features, dict):
            raise TypeError("claim_features must be a mapping of structured fields.")
        missing = [feature for feature in self.features if feature not in claim_features]
        response: dict[str, Any] = {
            "status": "insufficient_information" if missing else "ok",
            "calibrated_probability": None,
            "decision_threshold": self.metadata.get("selected_threshold"),
            "review_recommendation": "insufficient_information",
            "risk_category": None,
            "model_name": self.metadata.get("algorithm"),
            "calibration_method": self.metadata.get("calibration_method"),
            "model_version": self.metadata.get("model_version"),
            "missing_feature_warnings": missing,
            "limitations": [_DISCLAIMER],
        }
        if missing:
            response["limitations"].append(
                "No values were invented for missing required structured features."
            )
            return response

        row = pd.DataFrame(
            [{feature: claim_features[feature] for feature in self.features}],
            columns=self.features,
        )
        warnings = self._unknown_category_warnings(row)
        probabilities = extract_positive_class_probabilities(self.model, row)
        probability = float(probabilities[0])
        threshold = float(self.metadata["selected_threshold"])
        approved_tiers = self.metadata.get("risk_tiers", {})
        tier = None
        if approved_tiers.get("supported"):
            medium = float(approved_tiers["medium_boundary"])
            high = float(approved_tiers["high_boundary"])
            tier = (
                "High risk"
                if probability >= high
                else "Medium risk"
                if probability >= medium
                else "Low risk"
            )
        response.update(
            {
                "status": "ok",
                "calibrated_probability": probability,
                "review_recommendation": (
                    "manual_review_recommended"
                    if probability >= threshold
                    else "standard_assessment"
                ),
                "risk_category": tier,
                "missing_feature_warnings": warnings,
            }
        )
        if any(pd.isna(value) for value in row.iloc[0].tolist()):
            response["missing_feature_warnings"].append(
                "One or more supplied feature values are missing; training-fitted "
                "imputers will handle them."
            )
        return response

    def _unknown_category_warnings(self, row: pd.DataFrame) -> list[str]:
        """Warn when an unseen category will be ignored by one-hot preprocessing."""
        try:
            frozen = self.model.calibrated_classifiers_[0].estimator
            base_pipeline = frozen.estimator
            transformer = base_pipeline.named_steps["preprocessing"].named_steps[
                "preprocessor"
            ]
            categorical = transformer.named_transformers_["categorical"]
            encoder = categorical.named_steps["one_hot"]
            categories = dict(zip(self.categorical_features, encoder.categories_))
        except (AttributeError, KeyError, IndexError):
            return []
        warnings = []
        for feature in self.categorical_features:
            value = row.iloc[0][feature]
            if pd.isna(value):
                continue
            if value not in categories[feature]:
                warnings.append(
                    f"Unseen category for {feature!r}; the fitted encoder will "
                    "ignore it rather than invent a category."
                )
        return warnings

