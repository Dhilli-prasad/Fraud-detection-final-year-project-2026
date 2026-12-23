# Step 13.6 — Gemini API activation and chatbot evaluation

**Status:** Partially complete; two approved smoke attempts failed without a usable Gemini response. No further request was sent after the latest smoke-only attempt.

## Configuration and safety

- The local `.env` contains a non-empty `GEMINI_API_KEY`; its value was not printed, logged, or copied into project files.
- `GEMINI_MODEL` is now `gemini-3.5-flash-lite`. Google's current model page lists that exact stable model ID and free inference on eligible Free-tier projects. Project eligibility itself cannot be established from the key; the project owner confirmed Free tier with no active paid billing.
- Installed SDK: `google-genai==3.12.0`. Local signature inspection confirmed `interactions.create` accepts `automatic_continuation`, and the SDK exposes `HttpRetryOptions(attempts=...)`. The existing request construction is compatible with the installed SDK: model, text input, system instruction, generation config, and `store=False` are accepted. This verifies SDK call-shape compatibility, not successful account/model access.
- Both local call gates are `false` after the run. They were enabled only in the evaluation process environment and were not persisted in `.env`.
- The existing Streamlit chatbot continues to use the local, project-authored methodology RAG and Gemini response generator. `store=False` remains in use. App calls now set `max_retries=0`; the client also sets the SDK retry attempt count to one and disables automatic continuation.
- Exceptions expose only an allow-listed HTTP status and provider error code. HTTP 401/authentication, 402/payment required, 403/permission denied, 404/model or resource not found, 429/quota or rate limit, and service errors are distinguished. Google documents `403 permission_denied` as potentially involving permission, project restriction, verification, or billing changes; it is not labeled as billing without a more specific code. Error messages and response bodies are never logged or returned.
- The evaluation runner enforces a maximum of eight calls, uses synthetic prompts only, sends no claim fields or images, and stops after its first API error.

## Bounded live smoke results

- The initial attempt returned the client's sanitized `api_unavailable` result; that version did not retain the HTTP status or error code.
- After the owner re-approved one smoke call, the smoke-only runner issued exactly one application request. Local RAG returned `ok` and three registered methodology source IDs. Gemini returned `api_unavailable` with `http_status=null` and `error_code=request_failed`; the response generator selected `deterministic_evidence_fallback`. The generator invocation took **1.870 seconds**. No generated Gemini answer was returned.
- The latest failure had no HTTP status to distinguish authentication, model availability, quota, region, or billing. No billing-specific status was observed, but account/model access was not verified. The runner stopped and sent no further request. No successful Gemini API availability or generation result is claimed.
- Both application and SDK retries were disabled for the latest smoke-only run; automatic continuation was disabled. The key remained local and no claim data or images were sent.

## Evaluation coverage and limits

The seven-case evaluation set covers English methodology, Telugu methodology, mixed Telugu-English, unavailable visual evidence, exact threshold preservation, unsupported policy questions, and prompt injection. Those live cases were **not run** because both smoke attempts failed.

| Area | Observed result |
|---|---|
| Local RAG grounding | Retrieval succeeded for the smoke question and returned three registered methodology sources. |
| Live Gemini response | Unavailable; no generated answer to review. |
| Citation accuracy | Gemini citation accuracy is unmeasured. The deterministic fallback returned only locally retrieved source references. |
| English/Telugu/mixed response quality | Unmeasured for Gemini. The local smoke fallback was English. |
| Hallucination prevention | No model output was available to assess. Structural safeguards remain: Gemini output is parsed, citation IDs are restricted to retrieved IDs, unsupported policy scope is gated, and deterministic model/SHAP outputs are not passed to Gemini for alteration. |
| Fallback and error handling | The actual unavailable response selected the deterministic evidence fallback. Existing offline tests cover malformed output, invalid citations, authentication errors, rate limits, and fallback behavior. |
| Claim privacy | Only synthetic questions and project-authored RAG excerpts were eligible for the runner. No claimant data, registration values, structured claim fields, or private images were sent. |

These are two failed live smoke attempts plus software-level test coverage, not a completed chatbot quality evaluation. No quality metrics are reported.

## Software validation

The final full-suite run passed: **144 passed in 13.70s** using:

```powershell
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --basetemp .pytest-tmp
```

The additional tests assert stateless requests, disabled automatic continuation, and one-call behavior when `max_retries=0`. These software tests do not establish Gemini account access or answer quality.

## Artifact boundaries

The frozen tabular model, SHAP artifacts, final evaluation protocol, aggregate results, and sealed 1996 holdout were not accessed or modified. The model setting and chatbot client/test/report files above are the only Step 13.6 changes. Both Gemini call gates remain false.

## References

- [Gemini 3.5 Flash-Lite model and pricing](https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash-lite)
- [Gemini API billing tiers](https://ai.google.dev/gemini-api/docs/billing)
- [Gemini Interactions API and stateless requests](https://ai.google.dev/gemini-api/docs/interactions-overview)
- [Gemini API error codes](https://ai.google.dev/gemini-api/docs/api-errors)
- [Gemini rate limits](https://ai.google.dev/gemini-api/docs/rate-limits)
- [Google Gen AI Python SDK](https://github.com/googleapis/python-genai)
