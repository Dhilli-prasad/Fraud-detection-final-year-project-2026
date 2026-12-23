# InsureAI project status

**Research title:** Leakage-Aware and Calibrated Machine Learning for Explainable Auto Insurance Claim Fraud Risk Assessment  
**Status reviewed:** 2026-12-23  
**Overall:** Steps 1?9 are documented complete. Steps 10?11 remain partially complete because authorized damage/severity/plate datasets and model weights are missing. Step 12 has project-methodology RAG. Step 13.6 configured the local Gemini key and Flash-Lite model, but two approved smoke attempts returned `api_unavailable` and live response evaluation stopped. Step 13 is integrated. Step 14 completed one frozen, aggregate-only 1996 holdout evaluation under a pre-registered protocol; the holdout is sealed again. Step 15 documentation is drafted; data-dependent visual modules and Gemini response quality remain incomplete.

## Streamlit Community Cloud deployment review (2026-12-23)

- Root cause: `read_metadata()` previously read a local metadata JSON unconditionally. The selected model and metadata live under `artifacts/`, which `.gitignore` excludes, so a clean Cloud checkout has neither. Missing metadata now produces an unavailable state and pages requiring the frozen schema stop without prediction.
- The public source repository must not gain private claim databases, evidence images, datasets, or unapproved model files. The Cloud app can safely display status and research documentation without them; tabular inference remains blocked until the exact frozen model and metadata are authorized for a restricted deployment channel.
- Added `scripts/verify_cloud_artifacts.py`; it verifies model and metadata against hashes in `FINAL_EVALUATION_FREEZE.json` without loading pickle files or accessing dataset partitions. Local copies matched the frozen hashes during this review.
- Public mode (`INSUREAI_PUBLIC_DEMO_MODE=true` in Streamlit Secrets) disables user claim, registration, image, explanation, assistant, and storage workflows. This reduces public exposure but does not provide authentication or act as a security boundary. Never enter real claim information in this prototype.
- The public risk page now runs the frozen prediction service on two fixed synthetic inputs only. It does not accept arbitrary fields or access claim storage. Synthetic values use fitted categorical vocabularies and numeric 0/1 placeholders; they are not representative claim records.
- The local frozen XGBoost + sigmoid artifact (127,488 bytes) and metadata (11,508 bytes) matched the freeze hashes. Structural inspection found no embedded pandas training frame or claim-level identifiers. The Kaggle mirror is labeled CC0, but local docs note unauthenticated provenance and attribution to Angoss; separate model redistribution rights are unverified. No deployment bundle was staged.
- The root requirements now target the dashboard only. Development/test, optional Gemini/RAG, and OCR packages are separated into their existing/new profiles. Select Python 3.12 in Streamlit Community Cloud Advanced settings; `runtime.txt` does not select Community Cloud's Python version. Python 3.14 deployment is not verified.
- `CLOUD_DEPLOYMENT_REPORT.md` records the repository audit, artifact minimums, dependency/runtime notes, deployment restrictions, verification scope, and source-only Git commands.
- Local Python 3.12.10 inference passed on both synthetic inputs. Full suite: **150 passed**. A clean-root test renders all ten pages with model/data paths absent; tests also cover missing/corrupt metadata, model integrity, and that synthetic prediction does not touch claim storage.
- No frozen artifact, model threshold, dataset, secret, or claim record was modified or uploaded. The 1996 test set was not accessed. No Cloud deployment, paid Gemini request, commit, or push was performed.

## Verified milestone progress

| Step | Status | Evidence / qualification |
|---|---|---|
| 1. Environment setup | Documented complete | Python 3.12 project environment is present. Step 10 report records Python 3.12.10 and the installed CV utility/test packages. |
| 2. Project foundation | Implemented | Configs, research source packages, reports, and tests exist; Step 13 now supplies the application interface. |
| 3. Dataset collection and EDA | Documented complete | Dataset guide, audit, EDA profile artifacts, leakage report, and Step 3 summary exist. |
| 4. Leakage-safe preprocessing | Implemented/documented | Cleaning, feature audit, and chronological split modules and reports exist. 1994 train / 1995 validation / 1996 holdout is documented. |
| 5. Baseline training | Implemented/documented | Baseline training code, model artifacts, metrics, and report exist. |
| 6. Imbalance experiments | Implemented/documented | Experiment code, artifacts, metrics, and report exist. |
| 7. Probability calibration | Implemented/documented | Calibration code and sigmoid/isotonic artifacts/reports exist. |
| 8. Threshold selection | Implemented/documented | Frozen selection and reports exist. XGBoost + sigmoid threshold is `0.0413937886823599`; risk tiers are unsupported/disabled. |
| 9. Explainable AI | Implemented/documented | TreeSHAP raw-margin diagnostics and PermutationExplainer for calibrated probabilities are reported. No refit or final-test access is reported. |
| 10. YOLO damage detection and image comparison | **Partially complete** | Software foundation implemented: validation, conversion, guarded training/evaluation, inference, alignment, comparison, and synthetic tests exist. CarDD authorization pending; actual model training and evaluation pending. Google Colab selected. See `STEP_10_SUMMARY.md`. |
| 11. Registration detection and OCR | Manual-crop CPU OCR activated; plate detection/evaluation pending | Existing EasyOCR wrapper lazily uses local `english_g2.pth` and only runs on manual crops. Automatic localization weights remain unavailable. One synthetic rendered crop produced an incorrect, low-confidence recognition, so it was not confirmed. No authorized real-vehicle OCR evaluation or generalization claim. |
| 12. Gemini + RAG, English/Telugu | Project-methodology RAG activated; live generation unavailable | Preserved CPU `multilingual-e5-small`, built local FAISS index from three project-authored methodology documents, and evaluated 10 manually reviewed English/Telugu/mixed questions. Recall@1/3/5 and MRR were 1.00 on this small smoke set; all citations mapped to retrieved registered sources. Scope gate refuses insurance policy/regulatory topics. Step 13.6 made two approved synthetic smoke attempts; the latest returned `http_status=null`, `request_failed`, and deterministic RAG fallback. No live answer or model quality was measured. Both gates are now false. |
| 13. Streamlit integration | Implemented; research prototype | `app.py` uses `st.navigation` for ten modular pages. Frozen prediction service and calibrated SHAP service were exercised on one actual 1994 training row; SHAP reconstruction passed with residual below `5e-17`. Claim-scoped SQLite, validated private image uploads, manual registration verification, reporting, and availability states are integrated. Step 13.5 connects scoped RAG and manual-crop OCR. See `STEP_13_SUMMARY.md` and `STEP_13_5_SUMMARY.md`. |
| 14. Final evaluation and research documentation | One-shot tabular holdout complete | Protocol and evaluator hashes were frozen before the 1996 holdout was evaluated once. Actual aggregate metrics, bootstrap intervals, and fixed charts are in `reports/final_evaluation/`. No post-holdout model/threshold tuning. The holdout is sealed again. |
| 15. Final integration and dissertation | Partially complete | Architecture and dissertation draft use actual recorded results. Gemini response evaluation stopped after an unavailable smoke response; damage/severity/plate models remain blocked on authorized annotated datasets. |

## Current model and limitations

- Frozen research candidate: XGBoost with sigmoid calibration; threshold `0.0413937886823599`; risk tiers disabled. The saved metadata identifies it as `no_reliable_deployment_candidate`.
- Step 9 reports development-evaluation ROC AUC `0.6111`, average precision `0.0930`, precision `7.04%`, recall `90.11%`, false-positive rate `73.77%`, and `74.73%` of claims flagged at the frozen threshold. These are saved development-evaluation figures, not final-test results.
- Historical labels/features and claim-time availability are uncertain. The 1995 validation data informed prior model selection, so its subsets are not independent. Results do not establish performance on modern Indian insurance claims.
- The approved one-shot 1996 final evaluation is complete. `FINAL_EVALUATION_FREEZE.json` records the pre-access model, metadata, protocol, preprocessing config, and evaluator hashes. No row-level outputs were saved. Treat the holdout as sealed again and use only aggregate report artifacts.
- Visual detection is not fraud probability, and image comparison does not establish vehicle identity, damage timing, or causation. No automatic claim rejection is allowed.

## Architecture observed

- `src/preprocessing/`, `src/models/`, `src/calibration/`, and `src/decision/`: tabular data handling, experiments, calibration, and research decision service.
- `src/explainability/`: saved-model SHAP/explanation workflow.
- `src/computer_vision/`: image validation and evidence handling, COCO conversion and dataset audit, optional YOLO detector, training/evaluation helpers, alignment, comparison, and visual-claim orchestration.
- `src/insurance_fraud/{registration,rag,dashboard,...}/`: reserved product namespaces; registration, RAG, and dashboard directories have no implementation beyond package initializers.
- `configs/`: milestone-specific configuration. `configs/vehicle_damage.yaml` proposes YOLO11n settings and explicitly disables test-split use.
- `datasets/`, `artifacts/`, and `reports/`: local data/model outputs and research records. Keep secrets and private artifacts out of version control.

## Step 10 actual state and blockers

- **Software foundation:** implemented and preserved. **Actual damage-model training:** pending. **CarDD authorization:** pending. **Training environment:** Google Colab with CUDA GPU selected. Step 10 remains partially complete until an authorized dataset is audited and a model is trained and evaluated.
- Local vehicle-damage audit recorded 0 train and 0 validation images; no damage annotations or damage-specific weights are present. The final image test split was not audited.
- `datasets/metadata/vehicle_damage_access.template.json` is a template, not authorization. `STEP_10_SUMMARY.md` reports that CarDD written permission is pending.
- Hardware check on 2026-12-23: Intel Core i5-1235U (10 cores / 12 threads), 15.69 GiB total RAM / 2.60 GiB available, Intel Iris Xe integrated graphics, no NVIDIA driver/tooling, no dedicated VRAM, and 70.2 GiB free on E:. Project environment is Python 3.12.10 x64. PyTorch and Ultralytics are absent; CUDA cannot be used locally. A CUDA Colab GPU is the practical training path.
- Official CarDD archive size is not published. A third-party Hugging Face mirror reports 3.06 GB, which is not an official size and does not grant redistribution rights. No dataset or weights were downloaded, and no packages were installed.
- CarDD remains the recommended primary dataset because its published six damage-type categories and COCO box/mask annotations fit the study. Prior written author consent is required. Two CC BY 4.0 alternatives are recorded in `reports/computer_vision/VEHICLE_DAMAGE_DATASET_REPORT.md`, with class/provenance caveats. The alternatives are not class-equivalent replacements.
- The existing training notebook is CUDA and permission gated. It now selects an initial batch of 4/8/16 using GPU VRAM (<12 / 12–<20 / ≥20 GiB). Its Python code cells parse successfully; no training cell was executed.
- Existing train/evaluate helpers support YOLO11n transfer learning, configured train-time augmentation, train/validation-only data YAML and fingerprints, checkpoint saving, validation metrics, and inference with local damage-specific weights/metadata. No actual checkpoint exists. The trainer initializes `YOLO("yolo11n.pt")`, which can fetch initialization weights when run; that has not happened.
- Remaining blockers: written dataset authorization and official archive; verified archive layout and train/validation audit; access to an approved CUDA Colab runtime; smoke test; full training and validation; and verified same-vehicle before/after pairs if comparison is to be validated. No final image test access is allowed during these steps.
- The detector correctly returns `model_unavailable` without matching local weights and metadata. Comparison requires reliable alignment and leaves identity/timing unverified. Severity is unavailable. Visual findings stay separate from fraud scores.
- Therefore Step 10 is not complete as a trained/evaluated model milestone. Data permission and verified data are prerequisites for model results; GPU training is an additional execution prerequisite.

## Test and repository observations

- Existing test baseline: **93 passed** using `.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --basetemp .pytest-tmp`.
- A default pytest invocation first encountered Windows sandbox permission errors while enumerating the user Temp directory and writing `.pytest_cache`; rerunning with a workspace-local basetemp and cache disabled passed. No application code was changed to address this environment issue.
- Root `git status` cannot run because this workspace has no `.git` directory; checking the project and ancestor paths found no enclosing repository. Do not infer clean/dirty version-control state.
- Updated `.gitignore` to explicitly exclude model checkpoint/export formats, pytest/notebook/temp caches, and private vehicle/claim evidence directories. Existing environment, secrets, dataset, and artifact exclusions remain.
- No application code, tabular model, or SHAP artifacts were changed. The approved Step 10 notebook now chooses a hardware-dependent initial batch. `STEP_10_SUMMARY.md` and the dataset/model reports include this review. README remains stale relative to Steps 3–10.

## Step 11 status and limitations

- Step 11 software foundation is implemented and covered by synthetic/service tests. Actual detector/OCR training and evaluation are pending. No registration dataset or plate-specific checkpoint was downloaded or found. Step 13.5 later installed the approved EasyOCR recognition weight only.
- Candidate access and license review is in `OCR_DATASET_REPORT.md`; the Indian_LPR paper reports legal restrictions preventing public release, Roboflow's page displays CC BY 4.0 but has detection labels only, and DataCluster access/license needs direct confirmation. No candidate is authorized by this review.
- `src/ocr/` contains local-only YOLO/EasyOCR wrappers, conservative normalization, limited format validation, plate preprocessing, reader/matcher, manual verification, and ground-truth metric functions. Step 13.5 installed CPU EasyOCR 1.7.2 and the official `english_g2.pth` recognition weights for manual crops only. Automatic plate detection remains unavailable.
- `notebooks/number_plate_training.ipynb` is gated and expects a manually staged authorized dataset. No model/dataset download or OCR training was run. The approved optional OCR profile was installed for manual-crop recognition.
- Visual claim integration is optional and preserves existing output keys. Registration is not proof of identity or fraud. No SQLite database was present; the existing opt-in evidence store is reused.
- Validation: **101 passed** using `.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --basetemp .pytest-tmp` (93 prior baseline plus eight Step 11 tests). Tests exercise synthetic fixtures and fake interfaces, not model quality.

## Step 12 activation status and limitations

- Installed: `google-genai 3.12.0`, `sentence-transformers 5.7.0`, `faiss-cpu 1.16.1`, `PyMuPDF 2.3`, `python-docx 1.2.0`, `python-dotenv 1.2.4`, CPU `torch 2.16.0`, and `transformers 5.27.1`. `pip check` reported no broken requirements.
- Downloaded the publisher's `intfloat/multilingual-e5-small` snapshot to ignored `artifacts/rag/model_cache/`. Hugging Face identifies MIT licensing; `model.safetensors` is 470,641,600 bytes (about 471 MB). Local CPU inference encoded English and Telugu query strings to a finite, unit-normalized 2 × 384 output. This was an embedding runtime smoke check, not retrieval evaluation.
- Before runtime verification, observed 15.69 GiB installed RAM, 2.01 GiB available RAM, and 68.96 GiB free on E:. Available RAM later measured 1.16 GiB after model installation/download. The embedding inference completed; avoid loading multiple large model services together.
- At Step 12 review time, no eligible external insurance source was indexed because the IRDAI page did not establish reuse permission. Step 13.5 later created an index only from original project-authored methodology documents; no external publication was ingested.
- Gemini SDK/configuration is present, but calls remain disabled; no API key was added and no paid API call occurred.

## Step 13 application status and limitations

- Ten pages: overview; new claim submission; claim risk assessment; vehicle damage analysis; registration verification; Explainable AI; AI insurance assistant; claim history; model performance/research methodology; settings/system status.
- Claim fields follow the frozen 23-feature metadata. Categorical menus come from the frozen fitted OneHotEncoder. The metadata defines no numeric ranges, so none are invented; numeric values are checked as integers.
- Actual frozen prediction and calibrated PermutationExplainer integration succeeded on one real 1994 training-split row as a software smoke check. The result was not saved or included as a metric. The explanation returned 23 contributions and passed reconstruction with residual `4.86e-17`. No 1996 final-test file was read.
- Local claim SQLite supports drafts, assessments, review data, search, status filtering, deletion, and configurable retention. Validated image files are stored under ignored `private_claim_images/`; JSON/Markdown exports mask registration values and omit direct evidence paths. The prototype has no authentication or encryption.
- Damage-specific and plate-detector weights remain missing. Step 13.5 installed EasyOCR recognizer weights for manual crops only. Gemini live requests remain disabled; the project-authored methodology RAG corpus is now locally indexed and retrieval-gated.
- Complete suite: **134 passed** with `.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --basetemp .pytest-tmp`. Streamlit AppTest overview startup passed. Loopback Streamlit startup returned HTTP 200; see `APPLICATION_TEST_REPORT.md`.
- At the Step 13 review, frozen tabular, SHAP, and Step 10/11 artifacts were not modified. The later approved Step 14 evaluation preserved model and SHAP artifacts; no commit or push occurred. See `FINAL_EVALUATION_FREEZE.json`.

## Step 13.5 runtime activation and limitations

- Runtime: Python 3.12.10 x64; `torch==2.16.0` and `torchvision==0.29.2` are CPU builds (`torch.cuda.is_available()` false); available RAM measured 2.26 GiB and free E: space 68.42 GiB. Existing E5 weights were preserved. Models were initialized separately; do not keep OCR and E5 loaded together on this machine.
- Installed versions: EasyOCR 1.7.2; Google Gen AI SDK 3.12.0; sentence-transformers 5.7.0; FAISS CPU 1.16.1; Transformers 5.27.1; python-dotenv 1.2.4; PyMuPDF 2.3; python-docx 1.2.0; Streamlit 1.69.0; torchvision 0.29.2; OpenCV headless 4.14.0.94; scikit-image 0.26.0; python-bidi 0.6.12; shapely 2.2.0; pyclipper 1.4.0; ninja 1.13.2. `pip check`: no broken requirements.
- EasyOCR source code is Apache-2.0. The official Model Hub lists `english_g2`; the upstream release weight matched the upstream configured MD5. The local `english_g2.pth` is 15,143,997 bytes. No detector/CRAFT weights were installed. One non-sensitive synthetic rendered crop with known text `ZZ99ZZ9999` was sent through the actual manual-crop reader; it returned `E2997799997`, confidence 0.31398, `low_confidence`, manual confirmation required. This is a failed synthetic OCR smoke check, not real-plate accuracy.
- RAG index: 3 original InsureAI methodology documents, 3 chunks/vectors, 384 dimensions, FAISS `IndexFlatIP`; registry permission is project-authored/approved. No external official insurance or policy documents were ingested. Ten manually reviewed English/Telugu/mixed retrieval questions yielded Recall@1/3/5 = 1.00, MRR = 1.00, and citation mapping correctness 10/10. Small smoke set only; no answer-generation evaluation. Policy/coverage/procedure/legal/regulatory questions are blocked without authoritative evidence.
- Gemini: official catalog lists `gemini-4-neon`; SDK and Interactions client are present. The account/region/model entitlement is not verified because no authorized API request was made. No paid request was sent. `GEMINI_API_ENABLED` and `GEMINI_PAID_CALLS_APPROVED` default to false and both are required. A bounded test plan is in `GEMINI_EVALUATION_PLAN.md`.
- Application integration: manual-crop OCR goes through existing RegistrationReader from the registration page; confidence/format confirmation remains human-controlled. The chatbot retrieves the approved methodology index and returns source references with deterministic fallback while Gemini is off. Claim and image evidence remain claim-scoped; deleting a claim now also removes attached chatbot history. Missing damage and plate detector models return unavailable. Streamlit was bound to 127.0.0.1 and both root and health endpoints returned HTTP 200.
- Security review: SQLite uses parameterized statements and claim-scoped lookups; uploads retain type/size/image validation and path containment. Sensitive exception text is not logged by these service paths. Claim data, OCR text, images, and SQLite files are unencrypted; no authentication exists. Claim deletion removes the claim row, associated images, and associated chat rows. Retention is local, not secure erasure (SQLite WAL/free pages and backups may persist); OS access must be restricted. App remains localhost only.
- Software test suite: **140 passed** using `.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --basetemp .pytest-tmp`. Tests exercise software behavior; the new protocol test uses synthetic arrays and does not access the holdout.
- Step 14 final holdout results: 4,083 rows; 213 positive labels (5.2168%). At frozen threshold 0.0413937886823599: average precision 0.106457, ROC AUC 0.659732, Brier 0.048703, log loss 0.198094, ECE 0.009334, precision 6.16%, recall 89.67%, false-positive rate 75.17%, and flagged workload 75.92%. Confusion matrix `[[961, 2909], [22, 191]]`. See the final evaluation report for bootstrap intervals and caveats.
- Steps 10/11/12/15 blockers: CarDD authorization and archive pending; no authorized damage/severity/plate datasets or weights; no local Gemini API key/account request; no authoritative reusable insurance policy sources. Visual/plate modules remain unavailable and no training metrics exist.

## 2026-12-23 continuation check

- Re-read `AGENTS.md`, `PROJECT_STATUS.md`, and `STEP_13_5_SUMMARY.md`. Existing Step 14 aggregate report, charts, protocol freeze manifest, Step 15 architecture documentation, and dissertation draft remain available. The 1996 holdout remains sealed; no final-test data or evaluator was accessed or rerun.
- Re-ran the requested full software suite with `.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --basetemp .pytest-tmp`: **140 passed in 44.33s**. This is a software regression result, not a model-quality measurement.
- At this earlier check, Gemini remained blocked: there was no local `.env` file and no live request had yet been attempted. Step 13.6 below supersedes this observation.
- Vehicle damage, severity, and automatic plate localization remain blocked on written dataset permissions, authorized staged datasets/annotations, and legitimate model assets. No model training, data download, optional package installation, or model metric generation occurred.

## Step 13.6 Gemini API activation and chatbot evaluation

- The owner configured a local Gemini key and confirmed the associated project is Free tier with no active paid billing. The configured model is now `gemini-3.5-flash-lite`. The key was checked only for non-empty presence and was never printed or logged.
- Two approved synthetic-only smoke attempts were made; both returned `api_unavailable`, and no Gemini text was received. The latest smoke-only call returned sanitized `http_status=null`, `error_code=request_failed`, and invoked the deterministic evidence fallback in 1.870s. No more requests were made.
- Live English, Telugu, mixed-language, grounding, Gemini citation, hallucination, and prompt-injection quality results remain unmeasured. The seven-case live suite was not run. The fallback result is not a successful Gemini integration result.
- `GEMINI_MODEL` is `gemini-3.5-flash-lite`; `GEMINI_API_ENABLED=false` and `GEMINI_PAID_CALLS_APPROVED=false` after evaluation. App Gemini requests now configure zero client retries, one SDK attempt, stateless `store=False`, and no automatic continuation.
- Official docs confirm `gemini-3.5-flash-lite` is a stable model ID and free-tier inference is available to eligible projects. The installed `google-genai==3.12.0` exposes the `interactions.create`, `automatic_continuation`, and `HttpRetryOptions` API used by the client.
- Error handling now retains only HTTP status and allow-listed codes for authentication, payment/billing, permission/project restrictions, model/resource not found, quota/rate limit, precondition, and service errors. The old smoke call has no retained status/code; current account or regional entitlement cannot be diagnosed without a newly approved API request.
- Final full software suite: **144 passed in 13.70s**. See `STEP_13_6_SUMMARY.md` and `reports/chatbot/STEP_13_6_EVALUATION.md` for scope and limitations.
- Frozen model and SHAP artifacts were preserved. The sealed 1996 final-test data was not accessed. Step 13.6 remains partially complete until a live generation succeeds and the planned chatbot cases can be evaluated without requiring paid access.
