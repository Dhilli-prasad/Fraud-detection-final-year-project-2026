# Steps 14–15 — final evaluation and research documentation

## Step 14: final evaluation

The project owner authorized evaluation through Step 15. Before opening the 1996 holdout, `FINAL_EVALUATION_PROTOCOL.md` and `scripts/run_final_evaluation.py` were finalized and hashed with the frozen model, metadata, and split config in `FINAL_EVALUATION_FREEZE.json`. The protocol fixes the 23-feature schema, `FraudFound` mapping, XGBoost + sigmoid model, 0.0413937886823599 threshold, metrics, 10-bin reliability calculation, chart set, and 2,000 row-bootstrap samples (seed 42). The script verified the frozen hashes and generated aggregate-only output.

The dataset had 4,083 rows and 213 positive labels (5.2168%). At the frozen threshold, AP was 0.106457, ROC AUC 0.659732, Brier 0.048703, log loss 0.198094, and 10-bin ECE 0.009334. Precision was 6.16%, recall 89.67%, FPR 75.17%, and 75.92% of claims were flagged for review. Confusion matrix (genuine/fraud rows and predictions): `[[961, 2909], [22, 191]]`. The 95% bootstrap intervals and plots are in `reports/final_evaluation/FINAL_TEST_EVALUATION_REPORT.md` and adjacent PNG files. This single historical holdout result is not a production claim and must not be used for further model selection.

## Step 15: completed documentation and blocked work

- Updated `APPLICATION_ARCHITECTURE.md` with Step 13.5 local RAG, manual-crop OCR, Gemini gates, and frozen evaluation flow.
- `DISSERTATION_DRAFT.md` contains draft abstract, methodology, results, limitations, ethics boundaries, and conclusion based on recorded results only.
- Existing project reports and this summary identify unresolved Step 10/11 model work, Gemini credential/access, and authoritative insurance-source gaps.
- No damage, severity, or plate-detection model was trained. `datasets/raw/vehicle_damage` and `datasets/raw/number_plates` contain placeholders only; CarDD permission remains pending. Do not infer or fabricate visual metrics.
- No live Gemini request was made: the local environment had no `GEMINI_API_KEY`, and both call gates were false. The requested approved account credential/access is still needed.
- The application continues to show damage and automated plate localization as unavailable. The existing manual-crop EasyOCR result remains low-confidence on its synthetic smoke image. No SHAP, threshold, or frozen tabular artifact was changed.

## Software validation

The full suite passed: **140 passed** with `.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --basetemp .pytest-tmp`. Tests exercise software behavior; they are separate from the single holdout evaluation and the synthetic OCR smoke check. The final-test script's protocol test uses synthetic arrays and does not open the holdout.

## Reproduction and integrity

The exact one-shot command is:

```powershell
.\.venv\Scripts\python.exe scripts\run_final_evaluation.py
```

It refuses to run if frozen model, metadata, config, protocol, or evaluator hashes changed. The holdout hash and aggregate metrics are saved in `reports/final_evaluation/final_test_metrics.json`. Do not rerun for model iteration or revise the frozen protocol based on the observed results.
