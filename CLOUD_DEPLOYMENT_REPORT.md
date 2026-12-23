# Streamlit Community Cloud deployment audit

**Review date:** 2026-12-23  
**Local runtime:** Python 3.12.10, Windows x64  
**Repository HEAD at review:** `7b95179` (`Fix Streamlit Cloud deployment`)  
**Scope:** deployment and app fixes only; no model changes, retraining, final-test access, Gemini request, or artifact upload.

## Findings

The `FileNotFoundError` came from `src/dashboard/app_services.py::read_metadata()` reading `artifacts/selected_model/provisional_calibrated_model.json` without checking for a missing file. The same artifact directory is excluded by `.gitignore`, so a clean GitHub checkout and Community Cloud instance do not contain either the local model or metadata. `app.py` imports `PAGES`; the page module calls the metadata service during rendering, which explains the traceback through `app.py` and `pages.py`.

Metadata loading now returns an empty mapping when the file is absent or malformed. Prediction, claim-input, performance, and assistant pages show an unavailable state when their required metadata or model is missing. No replacement prediction or explanation is synthesized. The application uses `Path(__file__).resolve()` roots and `pathlib` joins, which work on Windows and Linux.

## Repository and security audit

- Read `AGENTS.md`, `PROJECT_STATUS.md`, the deployment and architecture documentation, dependency profiles, dashboard services, and current Git ignore rules.
- The working tree contains uncommitted code and documentation changes for this task. No commit or push was performed. The configured `origin` matches the GitHub repository supplied by the owner.
- The model, metadata, SHAP manifest, datasets, SQLite files, evidence folders, `.env`, and Streamlit `secrets.toml` are excluded by `.gitignore`. A tracked-file path audit found no tracked SQLite database, private evidence image, model checkpoint, `.env`, or `secrets.toml`; `.env.example` is tracked and contains blank key values and disabled gates.
- Do not upload the local `artifacts/claims/claims.sqlite3`, `artifacts/chatbot/conversations.sqlite3`, or anything under `private_claim_images/`. The local ignored SQLite file was not opened or profiled during this audit.
- Community Cloud has no authentication or encryption for this app. `INSUREAI_PUBLIC_DEMO_MODE=true` disables claim submission, assessment, registration, image upload, interactive explanation, assistant, claim-history, and database settings pages. It must be configured in the Cloud Secrets field before making an app public. This is a use restriction, not access control.

## Frozen artifacts and integrity

Required for structured tabular inference:

1. `artifacts/selected_model/provisional_calibrated_model.joblib` — the frozen XGBoost estimator and sigmoid calibration pipeline.
2. `artifacts/selected_model/provisional_calibrated_model.json` — matching feature schema, threshold, and model metadata.
3. The tracked `FINAL_EVALUATION_FREEZE.json` — integrity record used by the service to reject missing or changed model/metadata files before deserialization.

The local SHA-256 values match the `model` and `metadata` entries in `FINAL_EVALUATION_FREEZE.json`. `scripts/verify_cloud_artifacts.py` checks these hashes without loading the pickle. It must be run against any private staged deployment copy before use. The freeze record itself is tracked and does not contain holdout rows.

The selected candidate is explicitly marked `no_reliable_deployment_candidate`; even with its files supplied, it remains a research-only score requiring human review. The model and threshold were not changed.

The SHAP service is not a serialized explainer. It also requires:

- `artifacts/explainability/explanation_manifest.json`;
- the authorized development training background at `datasets/processed/insurance_claims/splits/development/train.csv`;
- the SHAP dependency and its compatible runtime packages.

The training CSV is excluded from Git and should not be placed in a public repository. Cloud SHAP therefore stays unavailable unless the owner approves a privacy-reviewed alternative. Damage detection and plate localization lack authorized trained weights. RAG requires its local index and embedding cache; they are not committed. These optional services remain unavailable without their full authorized assets.

No artifact was staged or uploaded. A private repository or other approved restricted deployment channel must be arranged and rights for distributing the frozen model must be confirmed before restoring Cloud inference. Never place binary model payloads or keys in source code or public Secrets.

## Dependencies and Python

The root `requirements.txt` now describes dashboard runtime packages only. Research/test packages are in `requirements-dev.txt`; Gemini/RAG and OCR stay in `requirements-chatbot.txt` and `requirements-ocr-cpu.txt`. This avoids installing sentence-transformers, FAISS, EasyOCR, or test/training packages for a public dashboard that does not have their assets.

The installed local versions observed were Streamlit 1.69.0, scikit-learn 1.10.0, XGBoost 3.5.0, SHAP 0.54.1, pandas 3.1.2, and NumPy 2.5.5. Local model and test execution passed in Python 3.12.10. A Linux Community Cloud install was not available in this workspace, so Linux wheel resolution and hosted inference are not claimed as tested.

Select Python **3.12** in the app's Community Cloud **Advanced settings**. Community Cloud does not use `runtime.txt` to select Python; it uses the configured version. Python 3.14 is not the tested runtime for the frozen model stack. Official guidance: [Community Cloud deployment settings](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) and [dependency configuration](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies).

## Gemini, RAG, and storage

Gemini reads the API key and both gates from environment variables or Streamlit Secrets. The key is not rendered. `GEMINI_API_ENABLED` and `GEMINI_PAID_CALLS_APPROVED` must both be true; absent values remain false. No paid/live call was made. Deterministic service fallback remains available locally when Gemini or optional RAG dependencies/assets are unavailable.

For public Cloud, store `INSUREAI_PUBLIC_DEMO_MODE = "true"` in Secrets. Do not add real claim values, registrations, or images. Claim and conversation SQLite storage is local and unencrypted, has no authentication, and is not durable across Cloud restarts. Public mode does not create or access claim storage. The setting can be bypassed by a deployment administrator, so it must not be treated as a security boundary.

## Verification completed

- Added missing/corrupted metadata handling and explicit missing-model states.
- Added public demo gating and a clean-checkout page-render test covering all ten pages without local model, metadata, or dataset files.
- Added a frozen model/metadata hash verification utility.
- Full Python 3.12.10 test suite: **148 passed** using `python -m pytest -q -p no:cacheprovider --basetemp .pytest-tmp`. These tests use authorized local artifacts where existing tests already do so; they do not read the 1996 final-test CSV.
- Locally available model inference and validated SHAP behavior remain covered by the existing service tests. Hosted inference and hosted SHAP were not run because the authorized assets are not committed.
- No Gemini live request, artifact transfer, dataset read, model training, or commit/push was performed.

## Deployment steps

1. Review and commit the source-only changes below; do not add datasets, local SQLite databases, private images, `.env`, or `secrets.toml`.
2. In Community Cloud, select Python 3.12 in Advanced settings.
3. Set `INSUREAI_PUBLIC_DEMO_MODE = "true"` in Secrets before public access. Gemini gates should remain false unless independently approved.
4. Deploy the source checkout. Until an authorized frozen model and metadata are supplied through a restricted channel, expect model, SHAP, damage, OCR, and RAG services to report unavailable.
5. For a private deployment copy, run `python scripts/verify_cloud_artifacts.py <artifact-root>` and verify the exact matched artifacts before configuring the app. Do not include the development training CSV in a public source repository.

Suggested source-only Git commands (review `git status` and the staged diff before commit):

```powershell
git status --short
git add README.md PROJECT_STATUS.md CLOUD_DEPLOYMENT_REPORT.md requirements.txt requirements-dev.txt src/chatbot/gemini_client.py src/dashboard/app_services.py src/dashboard/pages.py scripts/verify_cloud_artifacts.py tests/test_step13_application.py
git add -u -- runtime.txt
git diff --cached --check
git diff --cached --stat
git diff --cached
git commit -m "Harden Streamlit Cloud deployment"
git push origin HEAD
```

These commands are instructions only; no Git write operation was run.
