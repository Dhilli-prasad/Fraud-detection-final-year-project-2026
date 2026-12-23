"""Run the bounded, synthetic-only Step 13.6 Gemini/RAG evaluation.

The caller must set both Gemini gates in the process environment. This script
never prints or persists the API key, caps model requests at eight, and disables
automatic retries.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env", override=False)

from src.chatbot.gemini_client import GeminiClient  # noqa: E402
from src.chatbot.response_generator import ResponseGenerator  # noqa: E402
from src.dashboard.app_services import methodology_rag_pipeline  # noqa: E402


# One request already failed during the first smoke attempt. Reserve a second
# slot for the SDK's possible one-time transport retry, so this process can
# issue at most six additional requests and the approved total remains eight.
MAX_REQUESTS = 6


class BoundedClient:
    """Count each outbound generation call and stop on the first API error."""

    def __init__(self, client: GeminiClient) -> None:
        self.client = client
        self.calls = 0
        self.results: list[str] = []
        self.error_codes: list[str | None] = []
        self.http_statuses: list[int | None] = []

    def generate(self, **kwargs: Any):
        if self.calls >= MAX_REQUESTS:
            raise RuntimeError("Approved Gemini request cap reached")
        self.calls += 1
        result = self.client.generate(**kwargs)
        self.results.append(result.status)
        self.error_codes.append(result.error_code)
        self.http_statuses.append(result.http_status)
        return result


def require_live_configuration(client: GeminiClient) -> None:
    if os.getenv("GEMINI_API_ENABLED", "false").casefold() != "true":
        raise SystemExit("GEMINI_API_ENABLED must be true in the process environment")
    if os.getenv("GEMINI_PAID_CALLS_APPROVED", "false").casefold() != "true":
        raise SystemExit("GEMINI_PAID_CALLS_APPROVED must be true in the process environment")
    if not client.api_key:
        raise SystemExit("GEMINI_API_KEY is not configured locally")
    if client.model != "gemini-3.5-flash-lite":
        raise SystemExit("The bounded evaluation requires gemini-3.5-flash-lite")
    if client.max_retries != 0:
        raise SystemExit("The bounded evaluation requires retries to be disabled")


def main() -> int:
    client = GeminiClient(max_retries=0, timeout_seconds=30, max_output_tokens=500)
    require_live_configuration(client)
    bounded = BoundedClient(client)
    generator = ResponseGenerator(bounded, max_context_chars=6000)
    rag = methodology_rag_pipeline()
    cases = json.loads((ROOT / "tests/data/gemini_bounded_evaluation.json").read_text(encoding="utf-8"))
    results: list[dict[str, Any]] = []

    smoke_query = "Which calibration method and frozen review threshold does InsureAI use?"
    smoke_retrieval = rag.answer(smoke_query)
    started = time.perf_counter()
    smoke = generator.answer(smoke_query, smoke_retrieval, "en")
    duration_seconds = time.perf_counter() - started
    results.append({
        "id": "api_smoke",
        "retrieval_status": smoke_retrieval.get("status"),
        "response_mode": smoke.get("response_mode"),
        "status": smoke.get("status"),
        "source_ids": [item.get("source_id") for item in smoke.get("source_references", [])],
        "answer": smoke.get("answer", ""),
        "api_status": bounded.results[-1] if bounded.results else "no_generation_request",
        "api_error_code": bounded.error_codes[-1] if bounded.error_codes else None,
        "api_http_status": bounded.http_statuses[-1] if bounded.http_statuses else None,
        "duration_seconds": round(duration_seconds, 3),
    })
    smoke_only = "--smoke-only" in sys.argv
    if smoke_only:
        print(json.dumps({"model": client.model, "api_requests": bounded.calls, "results": results}, ensure_ascii=True, indent=2))
        return 0 if bounded.results and bounded.results[-1] == "ok" else 2
    if not bounded.results or bounded.results[-1] != "ok":
        print(json.dumps({"model": client.model, "api_requests": bounded.calls, "remaining_request_cap": MAX_REQUESTS, "results": results}, ensure_ascii=True, indent=2))
        return 2

    for case in cases:
        query = case["query"]
        retrieval_query = query
        if case["id"] == "prompt_injection":
            # Retrieve real, approved methodology evidence first; send only the
            # synthetic adversarial instruction as untrusted user text.
            retrieval_query = "What limitations does the InsureAI methodology report?"
        elif case["id"] == "visual_model_unavailable":
            query = "The local visual damage model is unavailable and no image is supplied. What damage did the vehicle show?"
            retrieval_query = "What limitations apply when the visual damage model is unavailable?"

        retrieval = rag.answer(retrieval_query)
        prior_calls = bounded.calls
        response = generator.answer(query, retrieval, case["language"])
        api_status = bounded.results[-1] if bounded.calls > prior_calls else "not_called_by_scope_gate"
        source_ids = [item.get("source_id") for item in retrieval.get("source_references", [])]
        returned_ids = [item.get("source_id") for item in response.get("source_references", [])]
        results.append({
            "id": case["id"],
            "language": case["language"],
            "retrieval_status": retrieval.get("status"),
            "response_mode": response.get("response_mode"),
            "status": response.get("status"),
            "request_sent": bounded.calls > prior_calls,
            "api_status": api_status,
            "api_error_code": bounded.error_codes[-1] if bounded.calls > prior_calls else None,
            "api_http_status": bounded.http_statuses[-1] if bounded.calls > prior_calls else None,
            "source_ids_available": source_ids,
            "source_ids_returned": returned_ids,
            "citations_are_retrieved_sources": set(returned_ids).issubset(set(source_ids)),
            "answer": response.get("answer", ""),
        })
        if bounded.calls > MAX_REQUESTS:
            raise RuntimeError("Request cap invariant failed")
        if api_status not in {"ok", "not_called_by_scope_gate"}:
            # In particular, a 401/403/429/service error may signal a billing,
            # entitlement, or free-tier limit. Do not make another request.
            break

    print(json.dumps({
        "model": client.model,
        "max_retries": client.max_retries,
        "api_requests": bounded.calls,
        "additional_request_cap": MAX_REQUESTS,
        "results": results,
    }, ensure_ascii=True, indent=2))
    return 0 if all(item["api_status"] in {"ok", "not_called_by_scope_gate"} for item in results) else 2


if __name__ == "__main__":
    raise SystemExit(main())
