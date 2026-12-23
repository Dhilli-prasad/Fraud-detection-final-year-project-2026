# Visual claim assessment and Step 11 integration

The existing visual claim service remains the single orchestration boundary. Its previous damage-comparison keys remain present; registration reading is an optional injected service. The response separates before/after damage observations, comparison details, registration observations, image warnings, model versions, and evidence references. When no registration service is configured, registration status is explicitly unavailable/insufficient.

Registration mismatches and damage detections are review cues only. The service does not emit a tabular fraud probability, severity estimate, identity/causation decision, or automatic rejection. Private evidence storage is opt-in. No SQLite database was present, so Step 11 uses the existing claim evidence store and does not introduce a database.

As of 2026-12-23, no trained plate detector or OCR weights exist, so actual claims cannot be processed by these modules. Model performance is unmeasured; see `OCR_EVALUATION_REPORT.md`.
