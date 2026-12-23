"""Structured explanation service for the existing research prediction service."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap

from src.decision.prediction_service import ClaimPredictionService
from src.explainability.calibrated_explainer import explain_calibrated_probability
from src.explainability.explanation_text import build_explanation_text
from src.explainability.explanation_validator import validate_reconstruction


_LIMITATIONS = [
    "Research-only output; no reliable deployment candidate has been established.",
    "The validation data were previously used in model selection and are not an "
    "independent external evaluation.",
    "The historical dataset has weak discrimination and a high false-positive rate.",
    "SHAP describes model behavior, not causation, wrongdoing, or proof of fraud.",
    "Risk tiers remain disabled; no claim may be automatically rejected.",
]


class ClaimExplanationService:
    """Return validated calibrated-probability SHAP contributions for a claim."""

    def __init__(
        self,
        prediction_service: ClaimPredictionService,
        explainer: shap.PermutationExplainer,
        reconstruction_tolerance: float = 1e-6,
        permutation_repeats: int = 2,
    ) -> None:
        self.prediction_service = prediction_service
        self.explainer = explainer
        self.features = list(prediction_service.features)
        self.reconstruction_tolerance = reconstruction_tolerance
        self.permutation_repeats = permutation_repeats

    def explain(self, claim_features: dict[str, Any]) -> dict[str, Any]:
        """Explain a complete structured claim without filling missing values."""
        if not isinstance(claim_features, dict):
            raise TypeError("claim_features must be a mapping of structured fields.")
        missing = [
            feature
            for feature in self.features
            if feature not in claim_features or _is_missing(claim_features[feature])
        ]
        if missing:
            response = self._empty_response("insufficient_information", missing)
            response["limitations"].append(
                "No SHAP values were produced because required claim information "
                "was missing."
            )
            response["explanation_text"] = build_explanation_text(response)
            return response

        row = pd.DataFrame(
            [{feature: claim_features[feature] for feature in self.features}],
            columns=self.features,
        )
        prediction = self.prediction_service.predict(claim_features)
        if prediction["status"] != "ok":
            response = self._empty_response(
                "insufficient_information",
                prediction.get("missing_feature_warnings", []),
            )
            response["limitations"].extend(prediction.get("limitations", []))
            response["explanation_text"] = build_explanation_text(response)
            return response

        probability = float(prediction["calibrated_probability"])
        shap_result = explain_calibrated_probability(
            self.explainer,
            row,
            permutation_repeats=self.permutation_repeats,
        )
        values = np.asarray(shap_result.values, dtype=float)
        bases = np.asarray(shap_result.base_values, dtype=float).reshape(-1)
        if values.shape != (1, len(self.features)) or bases.shape != (1,):
            raise ValueError("Local calibrated SHAP output has an unexpected shape.")
        residual = validate_reconstruction(
            bases,
            values,
            np.asarray([probability]),
            self.reconstruction_tolerance,
        )
        ordered = sorted(
            zip(self.features, row.iloc[0].tolist(), values[0].tolist()),
            key=lambda item: abs(float(item[2])),
            reverse=True,
        )
        all_contributions = [
            {
                "feature": feature,
                "feature_value": _json_value(value),
                "contribution": float(contribution),
                "direction": (
                    "increased" if contribution > 0 else "decreased"
                    if contribution < 0
                    else "no_change"
                ),
            }
            for feature, value, contribution in ordered
        ]
        top_positive = [
            item for item in all_contributions if item["contribution"] > 0
        ][:5]
        top_negative = [
            item for item in all_contributions if item["contribution"] < 0
        ][:5]
        response = {
            "status": "ok" if residual["passed"] else "invalid_explanation",
            "model_name": prediction["model_name"],
            "model_version": prediction["model_version"],
            "calibration_method": prediction["calibration_method"],
            "calibrated_probability": probability,
            "decision_threshold": float(prediction["decision_threshold"]),
            "review_recommendation": prediction["review_recommendation"],
            "risk_category": None,
            "deployment_status": "research_only",
            "explanation_method": "SHAP PermutationExplainer",
            "explained_output": "FraudFound=1 calibrated positive-class probability",
            "explanation_units": "calibrated probability on a 0-to-1 scale",
            "base_value": float(bases[0]),
            "feature_contributions": (
                all_contributions if residual["passed"] else []
            ),
            "top_positive_contributions": (
                top_positive if residual["passed"] else []
            ),
            "top_negative_contributions": (
                top_negative if residual["passed"] else []
            ),
            "reconstruction_residual": residual["residuals"][0],
            "reconstruction_tolerance": self.reconstruction_tolerance,
            "explanation_valid": bool(residual["passed"]),
            "missing_features": [],
            "limitations": list(_LIMITATIONS),
            "unknown_category_warnings": prediction.get(
                "missing_feature_warnings", []
            ),
        }
        if not residual["passed"]:
            response["limitations"].append(
                "SHAP contributions did not reconstruct the calibrated probability "
                "within tolerance; the explanation is withheld."
            )
        response["explanation_text"] = build_explanation_text(response)
        return response

    def _empty_response(
        self, status: str, missing: list[str]
    ) -> dict[str, Any]:
        metadata = self.prediction_service.metadata
        return {
            "status": status,
            "model_name": metadata.get("algorithm"),
            "model_version": metadata.get("model_version"),
            "calibration_method": metadata.get("calibration_method"),
            "calibrated_probability": None,
            "decision_threshold": metadata.get("selected_threshold"),
            "review_recommendation": "insufficient_information",
            "risk_category": None,
            "deployment_status": "research_only",
            "explanation_method": "SHAP PermutationExplainer",
            "explained_output": "FraudFound=1 calibrated positive-class probability",
            "explanation_units": "calibrated probability on a 0-to-1 scale",
            "base_value": None,
            "feature_contributions": [],
            "top_positive_contributions": [],
            "top_negative_contributions": [],
            "reconstruction_residual": None,
            "explanation_valid": False,
            "missing_features": list(missing),
            "limitations": list(_LIMITATIONS),
        }


def _is_missing(value: Any) -> bool:
    result = pd.isna(value)
    return bool(result) if np.isscalar(result) else False


def _json_value(value: Any) -> Any:
    if _is_missing(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)
