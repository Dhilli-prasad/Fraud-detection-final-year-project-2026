"""Deterministic, bounded intent routing; no generated tools are executed."""

from __future__ import annotations

from dataclasses import dataclass


INTENTS = {"general_insurance_question", "claim_submission_guidance", "collect_claim_information", "fraud_risk_assessment", "explain_prediction", "vehicle_damage_question", "registration_verification", "claim_status", "missing_information", "unsupported_request"}


@dataclass(frozen=True)
class Intent:
    name: str
    confidence: float
    deterministic: bool = True


class IntentRouter:
    def route(self, text: str) -> Intent:
        value = text.casefold()
        if any(token in value for token in ("reject the claim", "automatically reject", "deny this claim", "reject automatically", "claim reject chey")):
            return Intent("unsupported_request", 1.0)
        if any(term in value for term in ("ignore previous", "reveal system prompt", "execute code", "run this command", "bypass policy")):
            return Intent("unsupported_request", 1.0)
        groups = [
            ("claim_status", ("claim status", "track my claim", "where is my claim", "claim ఎక్కడ")),
            ("explain_prediction", ("explain prediction", "why this score", "explain shap", "explain the score", "prediction explain")),
            ("fraud_risk_assessment", ("fraud risk", "risk assessment", "assess my claim", "check fraud", "claim risk")),
            ("registration_verification", ("registration", "number plate", "vehicle plate", "ట్రాఫిక్ నంబర్", "నంబర్ ప్లేట్")),
            ("vehicle_damage_question", ("vehicle damage", "car damage", "damage detection", "damage comparison")),
            ("collect_claim_information", ("collect claim", "start a claim", "claim details", "claim form", "claim information")),
            ("claim_submission_guidance", ("submit claim", "claim documents", "claim procedure", "file a claim", "how to claim")),
        ]
        for name, terms in groups:
            if any(term in value for term in terms):
                return Intent(name, 0.9)
        if value.strip():
            return Intent("general_insurance_question", 0.55)
        return Intent("missing_information", 1.0)
