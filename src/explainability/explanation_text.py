"""Deterministic, cautious wording for future investigator-facing explanations."""

from __future__ import annotations

from typing import Any


_WARNING = (
    "This experimental model has weak discrimination and a high false-positive "
    "rate. Its score is not proof of fraud and must not automatically reject a claim."
)


def build_explanation_text(response: dict[str, Any]) -> dict[str, Any]:
    """Describe SHAP contributions without implying causality or guilt."""
    if response.get("status") != "ok" or not response.get("explanation_valid"):
        return {
            "language": "en",
            "summary": "A valid explanation is unavailable for this claim.",
            "contribution_statements": [],
            "warning": _WARNING,
            "future_translation_ready": True,
            "telugu_translation_included": False,
        }

    statements = []
    for contribution in response["feature_contributions"]:
        feature = contribution["feature"]
        value = contribution["contribution"]
        if value > 0:
            statements.append(
                f"{feature} increased the model's estimated probability relative "
                "to its reference prediction."
            )
        elif value < 0:
            statements.append(
                f"{feature} decreased the model's estimated probability relative "
                "to its reference prediction."
            )
    if response["review_recommendation"] == "manual_review_recommended":
        summary = (
            "The experimental model flagged this claim for possible investigator "
            "review."
        )
    else:
        summary = (
            "The experimental model did not flag this claim for review at the "
            "frozen research threshold."
        )
    return {
        "language": "en",
        "summary": summary,
        "contribution_statements": statements,
        "warning": _WARNING,
        "future_translation_ready": True,
        "telugu_translation_included": False,
    }
