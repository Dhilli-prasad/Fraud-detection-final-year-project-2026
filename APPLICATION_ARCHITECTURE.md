# Application architecture

## Runtime flow

`app.py` registers the ten Streamlit `st.Page` entry points from `src/dashboard/pages.py`. Pages call cached, lazy factories in `src/dashboard/app_services.py`. Importing the app does not load YOLO, EasyOCR, Sentence Transformers, or SHAP models. The frozen tabular artifact is loaded when the new-claim page needs the fitted category list or when an assessment is requested. Calibrated SHAP is constructed only on the explanation action using the Step 9 manifest's sampled 1994 training rows.

```text
app.py / st.navigation
        └── src/dashboard/pages.py
            ├── app_services.py ── frozen prediction service
            │                    ├── calibrated SHAP (lazy)
            │                    ├── visual/registration services (lazy, weights absent)
            │                    └── existing chatbot service (Gemini off; RAG gated)
            └── ClaimStore ── local SQLite + private image directory
```

## Claim storage and privacy

`src/services/claim_store.py` stores claim ID, registration, supplied schema fields, local image paths, actual result dictionaries, timestamps and status. SQL statements use bound parameters. Images pass the existing validator and have a 12 MiB per-file limit; filenames and claim identifiers do not become path components. Deletion checks the resolved path remains below `private_claim_images/`. Claim database and images are ignored by `.gitignore`.

This is a single-workstation prototype without authentication, encryption at rest, or access-control guarantees. Do not place real claimant records on a shared or unmanaged system. Gemini is disabled, and private claim fields/images are not sent externally.

## Tabular and SHAP boundary

The app reads `artifacts/selected_model/provisional_calibrated_model.json` for the model schema, threshold and version and loads its matching frozen Joblib artifact via the existing service. It never trains or modifies model artifacts. Categorical UI allowlists are read from the fitted frozen OneHotEncoder; numeric ranges are not in metadata and are not invented. Missing fields prevent prediction.

The local explainer uses `src.explainability.build_calibrated_explainer` and the background row ordinals saved in `artifacts/explainability/explanation_manifest.json`, sourced from the 1994 training split. The page labels contributions as model behavior, not causation. Existing global development feature importance is displayed from Step 9 outputs. TreeSHAP is not presented as calibrated probability attribution.

## Visual and OCR boundaries

The existing visual comparison service is reused and called only on user action. Its damage detector has no verified local checkpoint/metadata. The registration reader has no authorized plate detector or local EasyOCR weights. The UI displays unavailable states; manual registration verification remains marked as manual and syntax-only validation is not identity/ownership verification. No visual result is merged into the tabular probability.

## Chat and RAG boundaries

The existing `ChatbotService` is used with local SQLite conversation history and deterministic fallback. Gemini uses `GEMINI_API_ENABLED=false`; configuring a key does not authorize a live request. The multilingual E5 runtime and CPU FAISS are installed, but `RagPipeline.retrieval_evaluated` must remain false until a document with recorded permission is indexed and manually labeled English/Telugu retrieval evaluation passes. No corpus/index is available yet.

## Reporting

Claim JSON/Markdown reports reflect saved service outputs only. They mask the registration value and omit direct image paths. Visual evidence, manual OCR confirmation, probability and SHAP remain separate report sections with limitations.

## Step 13.5 runtime state

`app_services.methodology_rag_pipeline()` validates and lazily loads the local 3-vector FAISS index and local multilingual E5 model. It refuses to provide retrieval until the small manually labeled methodology set is marked evaluated, and `RagPipeline` blocks policy, coverage, claims-process, legal, and regulatory requests when authoritative sources are absent. The source references are registry-backed. Gemini remains behind two environment gates and its account/region access is unverified until a successful authorized request.

The registration page uses the existing `RegistrationReader` on user-supplied manual crops with local CPU EasyOCR `english_g2` recognition weights. Plate localization remains unavailable. Low-confidence or ambiguous OCR requires a reviewer correction. No visual or OCR output is merged into fraud probability.

## Frozen final evaluation

`FINAL_EVALUATION_PROTOCOL.md`, the evaluator, the preprocessing config, and the frozen model/metadata were hashed in `FINAL_EVALUATION_FREEZE.json` before the one-shot 1996 holdout run. The evaluator writes only aggregate metrics, bootstrap intervals, and three fixed plots. It does not save row-level predictions or use holdout labels to alter the model, features, calibration, threshold, bins, or charts. Results and their SHA-256 provenance are in `reports/final_evaluation/`.
