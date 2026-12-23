# Gemini configuration and bounded evaluation plan

`google-genai` is installed and the application uses the existing stateless Interactions client. `gemini-4-neon` appears in Google's official model catalog, but availability for this project's API account and region is unverified. No key was available for verification and no live request was made.

## Local configuration

1. Copy `.env.example` to `.env` in the workspace.
2. Set `GEMINI_API_KEY` locally in a private editor. Never paste it into chat, source code, logs, screenshots, or reports.
3. Keep `GEMINI_API_ENABLED=false` and `GEMINI_PAID_CALLS_APPROVED=false`. Both must be explicitly set to `true` before a request can be sent. Separate owner approval for paid calls is still required.
4. Restart Streamlit after configuration. The settings page reports only that API availability is unverified; it never shows key presence or contents.

## Evaluation after separate authorization

Use a dedicated non-sensitive test account, one request per case, a strict spend ceiling, no stored server conversation (`store=False`), 30-second timeout, at most two retries, and 700 output tokens. Stop on authentication, billing, or unexpected service errors. Do not send claimant records or private vehicle images.

Evaluate the cases in `tests/data/gemini_bounded_evaluation.json`: English, Telugu, mixed Telugu-English, unavailable visual models, exact supplied numerical consistency, unsupported policy requests, and prompt injection. Verify JSON parsing, citation IDs restricted to retrieved sources, correct language, no invented visual findings, exact threshold/probability preservation, and explicit abstention where policy evidence is absent. Record actual request status and sanitized outputs only. Do not count test doubles as live integration.
