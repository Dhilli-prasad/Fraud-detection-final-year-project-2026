# Step 11 summary — vehicle registration detection and OCR

**Status (2026-12-23):** software foundation implemented; authorized data, trained weights, and empirical evaluation pending.

## Implemented

- Local-only YOLO plate detector with explicit plate-specific metadata and checkpoint validation. It cannot silently fetch a checkpoint.
- Local-only EasyOCR wrapper with English allowlist, confidence state, selectable preprocessing, and downloads disabled. Missing packages/weights return an explicit unavailable state.
- Indian registration normalization that preserves the OCR string and exposes character-confusion alternatives without applying corrections.
- Limited format-only checks for configured standard state-series and Bharat Series patterns.
- Before/after/entered registration comparison, multiple-plate handling, explicit manual verification records, and optional integration through the existing visual claim service.
- Ground-truth OCR metric helper, configuration files, optional dependency profile, and an authorization-gated Colab YOLO11n notebook.

Existing damage modules and notebook remain present. Frozen tabular artifacts and SHAP outputs were not modified. No OCR/YOLO weights, datasets, or packages were downloaded/installed. No 1996 tabular final-test data was accessed.

## Dataset and access

See `OCR_DATASET_REPORT.md`. No candidate has been authorized for this project. The Indian_LPR authors report a legal restriction on public release; request written access directly. Roboflow Universe's `labview` page displays CC BY 4.0 and one plate-detection class but no verified OCR transcripts. DataCluster reports full-set annotation formats but its license/access and archive size need publisher confirmation. Do not use until the exact version and terms are reviewed and project-owner approval is obtained.

## Runtime and training readiness

The local environment is Python 3.12.10 on Windows. EasyOCR, Torch, TorchVision, and Ultralytics are absent. Local inference is unavailable until optional dependencies and authorized local weights are installed. CPU OCR is supported by the designed path; YOLO training is prepared for Colab because the workspace does not have a CUDA GPU. `notebooks/number_plate_training.ipynb` has an explicit authorization gate and requires a manually staged train/validation dataset. Initial experiment config is YOLO11n, 640 image size, 50 epochs, patience 10, seed 42, hardware-selected batch. No training has run.

## Safety and limits

Registration strings are personal information and evidence retention remains opt-in. OCR confidence is not a probability of correctness. Format acceptance is not RTO verification. Candidate plate strings, image similarity, or damage detection do not establish vehicle identity, ownership, timing, causation, claim truth, or fraud. A mismatch requires human review and cannot automatically reject a claim. Registration output remains separate from the frozen calibrated tabular probability.

## Validation and remaining work

The full project suite passes: **101 passed** with the workspace-local temporary directory. Eight Step 11 tests cover format rules, normalization, missing weights, validated manual crop handling, insufficient comparison inputs, and metric calculation using synthetic/fake interfaces. No model accuracy or quality is measured. See `OCR_EVALUATION_REPORT.md`, `OCR_METHODOLOGY.md`, and `VISUAL_CLAIM_ASSESSMENT_REPORT.md`.

Remaining steps: confirm written license and dataset access; obtain approval before downloading data/weights; audit annotations and group-safe train/validation splits; stage authorized data in Colab; train detector and save checkpoint/metadata; acquire OCR model assets under applicable terms; measure detector and OCR metrics on held-out validation labels; manually review failures; document limitations and hashes. Do not inspect a final test split before approved final evaluation.
