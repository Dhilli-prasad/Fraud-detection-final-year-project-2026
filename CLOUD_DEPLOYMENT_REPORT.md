# Streamlit Community Cloud deployment audit

**Review date:** 2026-12-23  
**Local runtime:** Python 3.12.10, Windows x64  
**Repository HEAD at review:** `647d32e` (`Fix cloud deployment and add safe public demo mode`)
**Scope:** synthetic demo and artifact audit; no model changes, retraining, final-test access, Gemini request, or artifact upload.

## Findings

The `FileNotFoundError` came from `src/dashboard/app_services.py::read_metadata()` reading `artifacts/selected_model/provisional_calibrated_model.json` without checking for a missing file. The same artifact directory is excluded by `.gitignore`, so a clean GitHub checkout and Community Cloud instance do not contain either the local model or metadata. `app.py` imports `PAGES`; the page module calls the metadata service during rendering, which explains the traceback through `app.py` and `pages.py`.

Metadata loading now returns an empty mapping when the file is absent or malformed. Prediction, claim-input, performance, and assistant pages show an unavailable state when their required metadata or model is missing. No replacement prediction or explanation is synthesized. The application uses `Path(__file__).resolve()` roots and `pathlib` joins, which work on Windows and Linux.

## Repository and security audit

- Read `AGENTS.md`, `PROJECT_STATUS.md`, the deployment and architecture documentation, dependency profiles, dashboard services, and current Git ignore rules.
- At review start the working tree was clean at `647d32e`; current source and test changes are uncommitted. No commit or push was performed. The configured `origin` matches the GitHub repository supplied by the owner.
- The model, metadata, SHAP manifest, datasets, SQLite files, evidence folders, `.env`, and Streamlit `secrets.toml` are excluded by `.gitignore`. A tracked-file path audit found no tracked SQLite database, private evidence image, model checkpoint, `.env`, or `secrets.toml`; `.env.example` is tracked and contains blank key values and disabled gates.
- Do not upload the local `artifacts/claims/claims.sqlite3`, `artifacts/chatbot/conversations.sqlite3`, or anything under `private_claim_images/`. The local ignored SQLite file was not opened or profiled during this audit.
- Community Cloud has no authentication or encryption for this app. `INSUREAI_PUBLIC_DEMO_MODE=true` disables user claim submission, claim assessment, registration, image upload, interactive explanation, assistant, claim-history, and database settings. The risk page only offers two fixed synthetic input combinations and uses no database. Configure the flag in Cloud Secrets before making an app public. This is a use restriction, not access control.

## Frozen artifacts and integrity

Required for structured tabular inference:

1. `artifacts/selected_model/provisional_calibrated_model.joblib` — the frozen XGBoost estimator and sigmoid calibration pipeline.
2. `artifacts/selected_model/provisional_calibrated_model.json` — matching feature schema, threshold, and model metadata.
3. The tracked `FINAL_EVALUATION_FREEZE.json` — integrity record used by the service to reject missing or changed model/metadata files before deserialization.

The local SHA-256 values match the `model` and `metadata` entries in `FINAL_EVALUATION_FREEZE.json`:

| File | Size | SHA-256 |
|---|---:|---|
| `artifacts/selected_model/provisional_calibrated_model.joblib` | 127,488 bytes | `df45572ae819eb12f5d1965bc6ea602e72eff407a4b5d1ef7e1c11e68b1af773` |
| `artifacts/selected_model/provisional_calibrated_model.json` | 11,508 bytes | `24c2963d0d4c95ff08f4945a33e061dfab548f319b403bcb62fbc681fa07afc1` |

The pickle includes the frozen XGBoost estimator and sigmoid calibration wrapper. `scripts/verify_cloud_artifacts.py` checks these hashes from the deployment root without loading the pickle. The tracked freeze record itself contains no holdout rows.

The selected candidate is explicitly marked `no_reliable_deployment_candidate`; even with its files supplied, it remains a research-only score requiring human review. The model and threshold were not changed.

After hash verification, a bounded recursive object-graph inspection found a 127,488-byte `CalibratedClassifierCV` artifact with one `FrozenEstimator`, preprocessing pipeline, XGBoost classifier, and fitted categorical vocabularies. It found no pandas DataFrame or Series objects; the arrays were small schema/category/coefficient arrays, not row-level tables. The 11,508-byte metadata contains schema, model parameters/version, aggregate split counts and hashes, library versions, and limitations; no claim-level rows or direct identifiers were found. This inspection does not by itself establish lawful source acquisition or model redistribution rights.

The project dataset guide records CC0 1.0 on the Kaggle mirror, attributes the data to Angoss Knowledge Seeker, and says the exact local acquisition path was not independently authenticated. No separate written authorization to redistribute this model was found. Therefore the requested deployment bundle is **not authorized by evidence available in the repository** and was not created or uploaded. The project owner must confirm source and redistribution rights first.

The SHAP service is not a serialized explainer. It also requires:

- `artifacts/explainability/explanation_manifest.json`;
- the authorized development training background at `datasets/processed/insurance_claims/splits/development/train.csv`;
- the SHAP dependency and its compatible runtime packages.

The training CSV is excluded from Git and should not be placed in a public repository. Cloud SHAP therefore stays unavailable unless the owner approves a privacy-reviewed alternative. Damage detection and plate localization lack authorized trained weights. RAG requires its local index and embedding cache; they are not committed. These optional services remain unavailable without their full authorized assets.

No artifact was staged or uploaded. Once rights are confirmed, the simplest restricted channel is a dedicated **private GitHub deployment repository** containing the app source and only the two frozen files plus `FINAL_EVALUATION_FREEZE.json`. Community Cloud can read private repositories using a managed read-only deploy key; GitHub admin approval and Community Cloud's repository access scope are required ([Streamlit access details](https://docs.streamlit.io/deploy/streamlit-community-cloud/status)). This keeps the model out of the public source repo and requires no artifact credential or key in the app. Never add dataset files, SHAP background rows, private records, or model payloads to Streamlit Secrets.

## Dependencies and Python

The root `requirements.txt` now describes dashboard runtime packages only. Research/test packages are in `requirements-dev.txt`; Gemini/RAG and OCR stay in `requirements-chatbot.txt` and `requirements-ocr-cpu.txt`. This avoids installing sentence-transformers, FAISS, EasyOCR, or test/training packages for a public dashboard that does not have their assets.

The installed local versions observed were Streamlit 1.69.0, scikit-learn 1.10.0, XGBoost 3.5.0, SHAP 0.54.1, pandas 3.1.2, NumPy 2.5.5, joblib 1.6.0, Pillow 13.0.0, OpenCV 4.14.0, and PyYAML 6.0.5. The dashboard `requirements.txt` pins these direct runtime versions to the metadata recorded with the frozen estimator. Local `pip check` reported no broken requirements. A Linux Community Cloud install was not available, so Linux wheel resolution and hosted inference are not claimed as tested.

Select Python **3.12** in the app's Community Cloud **Advanced settings**. Community Cloud does not use `runtime.txt` to select Python; it uses the configured version. Python 3.14 is not the tested runtime for the frozen model stack. Official guidance: [Community Cloud deployment settings](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) and [dependency configuration](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies).

## Gemini, RAG, and storage

Gemini reads the API key and both gates from environment variables or Streamlit Secrets. The key is not rendered. `GEMINI_API_ENABLED` and `GEMINI_PAID_CALLS_APPROVED` must both be true; absent values remain false. No paid/live call was made. Deterministic service fallback remains available locally when Gemini or optional RAG dependencies/assets are unavailable.

For public Cloud, store `INSUREAI_PUBLIC_DEMO_MODE = "true"` in Secrets. Do not add real claim values, registrations, or images. Public risk assessment has two fixed synthetic examples, uses only schema fields and fitted encoder categories, and performs actual inference through the frozen service without database access. Numeric placeholders are 0 and 1 because the metadata has no approved numeric ranges; the combinations are not representative claims. Other claim and conversation SQLite storage is local and unencrypted, with no authentication. The flag is a use guard, not a security boundary.

## Verification completed

- Added missing/corrupted metadata handling and explicit missing-model states.
- Added public demo gating, frozen inference tests on both synthetic examples, and a clean-checkout page-render test covering all ten pages without local model, metadata, or dataset files.
- Added a frozen model/metadata hash verification utility.
- Full Python 3.12.10 test suite: **150 passed** using `python -m pytest -q -p no:cacheprovider --basetemp .pytest-tmp`. Tests include actual frozen inference on two fixed synthetic inputs and a public-mode UI run that fails if claim storage is touched. They do not read the 1996 final-test CSV.
- Direct local inference smoke observation (synthetic inputs only): example A returned probability `0.11993482233232292` / `manual_review_recommended`; example B returned `0.038436539084070194` / `standard_assessment`. These are outputs for arbitrary toy feature combinations, not measured performance, representative claims, or deployment evidence.
- Locally available frozen-model inference on both synthetic examples and validated SHAP behavior passed. Hosted inference and hosted SHAP were not run because the model is not committed and distribution rights are unverified.
- A clean Python 3.12 Linux environment could not be started. WSL distribution enumeration was denied and the Docker daemon was unavailable. Linux dependency installation and inference remain unverified.
- No Gemini live request, artifact transfer, dataset read, model training, or commit/push was performed.

## Deployment steps

1. Review and commit the source-only changes below; do not add datasets, local SQLite databases, private images, `.env`, or `secrets.toml`.
2. In Community Cloud, select Python 3.12 in Advanced settings.
3. Set `INSUREAI_PUBLIC_DEMO_MODE = "true"` in Secrets before public access. Gemini gates should remain false unless independently approved.
4. Deploy the source checkout with public mode enabled. Until model redistribution is authorized and artifacts are supplied privately, the synthetic inference page reports unavailable.
5. If written redistribution approval is obtained, create a private deployment repository from the source, stage only the model and matching metadata, retain the freeze record, and run `python scripts/verify_cloud_artifacts.py <artifact-root>`. Connect Community Cloud to that private repository using its managed deploy-key flow. Do not include datasets, the development training CSV, claim databases, registrations, images, or credentials.

Suggested source-only Git commands (review `git status` and the staged diff before commit):

```powershell
git status --short
git add README.md PROJECT_STATUS.md CLOUD_DEPLOYMENT_REPORT.md requirements.txt scripts/verify_cloud_artifacts.py src/dashboard/app_services.py src/dashboard/pages.py tests/test_step13_application.py
git diff --cached --check
git diff --cached --stat
git diff --cached
git commit -m "Harden Streamlit Cloud deployment"
git push origin HEAD
```

These commands are instructions only; no Git write operation was run.

After written distribution authorization, these separate commands stage the
two verified local artifacts into a **private deployment repository only**.
Replace the placeholder with an owner-controlled private repository URL. Do
not run them until the source and redistribution permission are confirmed:

```powershell
git clone https://github.com/Dhilli-prasad/Fraud-detection-final-year-project-2026.git insureai-cloud-private
Set-Location insureai-cloud-private
git remote set-url origin <PRIVATE_DEPLOYMENT_REPOSITORY_URL>
Copy-Item ..\artifacts\selected_model\provisional_calibrated_model.joblib artifacts\selected_model\
Copy-Item ..\artifacts\selected_model\provisional_calibrated_model.json artifacts\selected_model\
python scripts\verify_cloud_artifacts.py .
git add -f -- artifacts/selected_model/provisional_calibrated_model.joblib artifacts/selected_model/provisional_calibrated_model.json
git diff --cached --check
git diff --cached --stat
git commit -m "Stage authorized frozen inference artifacts"
git push origin HEAD
```
