"""Schema-driven claim field collection with no invented inputs or enum values."""

from __future__ import annotations

from typing import Any


class ClaimInformationCollector:
    def __init__(self, prediction_service: Any | None = None, *, feature_schema: dict[str, Any] | None = None, allowed_values: dict[str, list[Any]] | None = None) -> None:
        metadata = getattr(prediction_service, "metadata", {})
        self.schema = feature_schema or (metadata.get("feature_schema", {}) if isinstance(metadata, dict) else {})
        self.features = list(self.schema.get("input_features", []))
        if not self.features:
            raise ValueError("An approved prediction feature schema is required")
        self.numeric = set(self.schema.get("numeric_features", []))
        self.allowed_values = allowed_values or self.schema.get("allowed_values", {}) or {}
        self.prediction_service = prediction_service

    def questions(self, language: str = "en") -> list[dict[str, Any]]:
        return [{"field": field, "question": self._question(field, language), "type": "number" if field in self.numeric else "category", "allowed_values": self.allowed_values.get(field)} for field in self.features]

    def collect(self, values: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(values, dict):
            raise TypeError("Claim information must be a mapping")
        unknown = sorted(set(values) - set(self.features))
        valid: dict[str, Any] = {}
        errors: dict[str, str] = {}
        for field in self.features:
            if field not in values or values[field] is None or (isinstance(values[field], str) and not values[field].strip()):
                continue
            value = values[field]
            if field in self.numeric:
                if isinstance(value, bool):
                    errors[field] = "A numeric value is required."
                    continue
                try:
                    number = float(value)
                except (TypeError, ValueError):
                    errors[field] = "A numeric value is required."
                    continue
                if not number.is_integer():
                    errors[field] = "This field requires an integer value."
                    continue
                valid[field] = int(number)
            else:
                if not isinstance(value, str):
                    errors[field] = "A text category is required."
                    continue
                allowed = self.allowed_values.get(field)
                if allowed and value not in allowed:
                    errors[field] = "Value is outside the available category list."
                    continue
                valid[field] = value.strip()
        missing = [field for field in self.features if field not in valid]
        return {"status": "ok" if not missing and not errors and not unknown else "insufficient_information", "values": valid, "missing_fields": missing, "validation_errors": errors, "unsupported_fields": unknown, "requires_user_confirmation": not missing and not errors and not unknown}

    @staticmethod
    def _question(field: str, language: str) -> str:
        if language == "te":
            return f"దయచేసి {field} విలువను అందించండి."
        if language in {"te-en", "romanized-te"}:
            return f"Please enter {field} (దయచేసి విలువ ఇవ్వండి)."
        return f"Please provide {field}."
