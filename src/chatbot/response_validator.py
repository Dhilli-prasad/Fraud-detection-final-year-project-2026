"""Strict chatbot response shape validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from src.chatbot.intent_router import INTENTS


@dataclass
class ChatbotResponse:
    session_id: str
    claim_id: str | None
    status: str
    intent: str
    language: str
    answer: str
    source_references: list[dict[str, Any]]
    structured_prediction: dict[str, Any] | None
    explanation_summary: dict[str, Any] | None
    visual_evidence_status: dict[str, Any] | None
    missing_fields: list[str]
    manual_review_reasons: list[str]
    limitations: list[str]
    response_mode: str

    def validate(self) -> "ChatbotResponse":
        if not self.session_id or self.intent not in INTENTS or self.language not in {"en", "te", "te-en", "romanized-te"}:
            raise ValueError("Response identity, intent, or language is invalid")
        if self.status not in {"ok", "insufficient_knowledge", "insufficient_information", "unsupported_request", "model_unavailable", "api_unavailable", "manual_review_required", "manual_confirmation_required"}:
            raise ValueError("Response status is invalid")
        if not isinstance(self.answer, str) or not isinstance(self.source_references, list):
            raise ValueError("Response answer/references have invalid types")
        if self.claim_id is not None and not isinstance(self.claim_id, str):
            raise ValueError("claim_id must be a string or null")
        if any(not isinstance(values, list) for values in (self.missing_fields, self.manual_review_reasons, self.limitations)):
            raise ValueError("Response list fields must be lists")
        if any(not isinstance(item, str) for item in self.missing_fields + self.manual_review_reasons + self.limitations):
            raise ValueError("Response list fields must contain strings")
        if any(not isinstance(item, dict) for item in self.source_references):
            raise ValueError("Source references must be objects")
        for optional_dict in (self.structured_prediction, self.explanation_summary, self.visual_evidence_status):
            if optional_dict is not None and not isinstance(optional_dict, dict):
                raise ValueError("Optional service outputs must be objects or null")
        return self

    def to_dict(self) -> dict[str, Any]:
        return asdict(self.validate())
