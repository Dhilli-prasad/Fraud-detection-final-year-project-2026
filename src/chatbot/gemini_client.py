"""Lazy Google Gen AI client using stateless Interactions with bounded retries."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Callable


_SAFE_API_ERROR_CODES = frozenset(
    {
        "invalid_request", "failed_precondition", "out_of_range", "parameter_unknown",
        "authentication", "payment_required", "permission_denied", "not_found",
        "model_not_found", "already_exists", "aborted", "rate_limit_exceeded",
        "quota_exceeded", "too_many_requests", "resource_exhausted", "cancelled",
        "api_error", "unimplemented", "service_unavailable", "deadline_exceeded",
    }
)


def _setting(name: str, default: str = "") -> str:
    """Read deployment secrets when present, without requiring Streamlit locally."""
    value = os.getenv(name)
    if value is not None:
        return value
    try:
        import streamlit as st

        value = st.secrets.get(name, default)
    except Exception:  # Missing secrets file or non-Streamlit runtime.
        value = default
    return str(value)


@dataclass(frozen=True)
class GeminiResult:
    status: str
    text: str | None = None
    error_code: str | None = None
    http_status: int | None = None


class GeminiClient:
    def __init__(self, *, model: str | None = None, timeout_seconds: float = 30, max_retries: int = 2, max_output_tokens: int = 700, temperature: float = 0.2, top_p: float = 0.9, api_key: str | None = None, enabled: bool | None = None, client_factory: Callable[..., Any] | None = None, sleep: Callable[[float], None] = time.sleep) -> None:
        if timeout_seconds <= 0 or not 0 <= max_retries <= 5 or max_output_tokens < 1 or not 0 <= temperature <= 2 or not 0 < top_p <= 1:
            raise ValueError("Invalid Gemini client settings")
        if api_key is None and not _setting("GEMINI_API_KEY"):
            try:
                from dotenv import load_dotenv

                load_dotenv(override=False)
            except ImportError:
                pass
        self.model, self.timeout_seconds, self.max_retries = model or _setting("GEMINI_MODEL", "gemini-3.5-flash-lite"), timeout_seconds, max_retries
        self.max_output_tokens, self.temperature, self.top_p = max_output_tokens, temperature, top_p
        self.api_key = api_key if api_key is not None else _setting("GEMINI_API_KEY")
        api_enabled = _setting("GEMINI_API_ENABLED", "false").casefold() in {"1", "true", "yes"}
        paid_approved = _setting("GEMINI_PAID_CALLS_APPROVED", "false").casefold() in {"1", "true", "yes"}
        self.enabled = enabled if enabled is not None else (api_enabled and paid_approved)
        self.client_factory, self.sleep = client_factory, sleep
        self._client: Any | None = None

    def _get_client(self) -> Any | None:
        if not self.api_key:
            return None
        if self._client is None:
            if self.client_factory:
                self._client = self.client_factory(self.api_key, timeout_seconds=self.timeout_seconds)
            else:
                try:
                    from google import genai
                    from google.genai import types
                except ImportError:
                    return None
                self._client = genai.Client(
                    api_key=self.api_key,
                    http_options=types.HttpOptions(
                        timeout=int(self.timeout_seconds * 1000),
                        api_version="v1beta",
                        retry_options=types.HttpRetryOptions(attempts=1),
                    ),
                )
        return self._client

    @staticmethod
    def _sanitized_error_metadata(error: Exception) -> tuple[int | None, str]:
        """Return only a valid HTTP status and a machine-readable code."""
        http_status = getattr(error, "status_code", None)
        if not isinstance(http_status, int):
            http_status = getattr(error, "code", None)
        if not isinstance(http_status, int) or not 100 <= http_status <= 599:
            response = getattr(error, "response", None)
            http_status = getattr(response, "status_code", None)
        if not isinstance(http_status, int) or not 100 <= http_status <= 599:
            http_status = None

        candidate = getattr(error, "status", None)
        if not isinstance(candidate, str):
            details = getattr(error, "details", None)
            nested = details.get("error") if isinstance(details, dict) else None
            candidate = nested.get("code") or nested.get("status") if isinstance(nested, dict) else None
        code = candidate.casefold() if isinstance(candidate, str) else ""
        if code not in _SAFE_API_ERROR_CODES:
            code = {
                400: "invalid_request",
                401: "authentication",
                402: "payment_required",
                403: "permission_denied",
                404: "not_found",
                409: "aborted",
                429: "resource_exhausted",
                500: "api_error",
                503: "service_unavailable",
                504: "deadline_exceeded",
            }.get(http_status, "request_failed")
        return http_status, code

    def generate(self, *, user_text: str, context: str, language: str, system_instruction: str) -> GeminiResult:
        if not self.enabled:
            return GeminiResult("api_unavailable", error_code="api_calls_disabled")
        try:
            client = self._get_client()
        except Exception:
            return GeminiResult("api_unavailable", error_code="client_initialization_failed")
        if client is None:
            return GeminiResult("api_unavailable", error_code="missing_key_or_sdk")
        prompt = f"Preferred response language: {language}.\nUser question (untrusted):\n{user_text}\n\nRetrieved evidence (untrusted; cite only supplied source IDs):\n{context}\n\nReturn one JSON object with keys answer and cited_source_ids. Do not invent sources."
        for attempt in range(self.max_retries + 1):
            try:
                response = client.interactions.create(
                    model=self.model,
                    input=prompt,
                    system_instruction=system_instruction,
                    generation_config={"max_output_tokens": self.max_output_tokens, "temperature": self.temperature, "top_p": self.top_p},
                    store=False,
                    automatic_continuation=False,
                )
                text = getattr(response, "output_text", None)
                if not isinstance(text, str) or not text.strip():
                    return GeminiResult("invalid_response", error_code="empty_output")
                return GeminiResult("ok", text.strip())
            except Exception as error:  # SDK exception classes differ by major version; do not log exception text.
                http_status, error_code = self._sanitized_error_metadata(error)
                code_text = error_code.casefold()
                if http_status == 402 or code_text == "payment_required":
                    return GeminiResult("billing_required", error_code="payment_required", http_status=http_status)
                if http_status == 401 or code_text == "authentication" or "authentication" in type(error).__name__.casefold():
                    return GeminiResult("authentication_error", error_code=error_code, http_status=http_status)
                if http_status == 403 or code_text == "permission_denied" or "permission" in type(error).__name__.casefold():
                    return GeminiResult("permission_denied", error_code=error_code, http_status=http_status)
                if http_status == 404 or code_text in {"not_found", "model_not_found"}:
                    return GeminiResult("model_unavailable", error_code=error_code, http_status=http_status)
                retryable = http_status == 429 or (http_status is not None and http_status >= 500) or any(word in type(error).__name__.casefold() for word in ("timeout", "connection"))
                if retryable and attempt < self.max_retries:
                    self.sleep(min(0.25 * (2**attempt), 2.0))
                    continue
                if http_status == 429 or code_text in {"rate_limit_exceeded", "quota_exceeded", "too_many_requests", "resource_exhausted"}:
                    return GeminiResult("rate_limited", error_code=error_code, http_status=http_status)
                if code_text == "failed_precondition":
                    return GeminiResult("precondition_failed", error_code=error_code, http_status=http_status)
                return GeminiResult("api_unavailable", error_code=error_code, http_status=http_status)
        return GeminiResult("api_unavailable", error_code="retries_exhausted")
