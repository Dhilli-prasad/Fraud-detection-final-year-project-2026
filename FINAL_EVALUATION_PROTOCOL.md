# InsureAI final evaluation protocol — frozen before holdout access

**Protocol version:** 1.0  
**Authorized scope:** one final evaluation of the existing frozen tabular research model on the chronological 1996 holdout, after this protocol and the evaluator are hashed in `FINAL_EVALUATION_FREEZE.json`.  
**Status:** protocol prepared; holdout has not yet been accessed by this protocol.

## Evaluation object and inputs

- Candidate: the existing `artifacts/selected_model/provisional_calibrated_model.joblib` (XGBoost + sigmoid calibration), loaded without fitting, refitting, calibration, threshold selection, or mutation.
- Metadata: `artifacts/selected_model/provisional_calibrated_model.json`, including its frozen 23-feature schema and threshold `0.0413937886823599`.
- Data: `datasets/processed/insurance_claims/splits/holdout/final_test.csv`, only after the freeze manifest has been created and verified. Use the existing chronological split; do not remake or shuffle it.
- Target: `FraudFound`, mapped `No` to 0 and `Yes` to 1. Predictors are exactly the saved metadata feature list. `PolicyNumber`, representative identifier, year, and every non-schema column are excluded from model input.
- The holdout is evaluated once. Its labels or outcomes must not be used to alter features, model, calibration, threshold, preprocessing, bins, plots, or conclusions.

## Primary metrics

Report sample count, positive count/prevalence, mean predicted probability, average precision, ROC AUC, Brier score, log loss, 10-bin equal-width ECE, calibration intercept/slope, and the confusion counts and precision, recall, F1, F2, specificity, balanced accuracy, false-positive rate, false-negative rate, and flagged workload at the frozen threshold. Also report the conventional 0.5 operating point for comparability, with no threshold search. Calculate Brier skill against a fixed training-prior dummy of `409/6142`; do not estimate this baseline from holdout labels. Keep probability-quality, ranking, and threshold metrics in separate sections.

Use 2,000 row-bootstrap resamples with replacement and NumPy seed 42 for percentile 95% intervals of average precision, ROC AUC, Brier score, log loss, precision, recall, and flagged workload at the frozen threshold. Resamples missing either class are discarded and redrawn; record accepted and attempted resample counts. Bootstrap intervals describe this held-out sample and are not external-population uncertainty guarantees.

## Fixed figures and reporting

Create one ROC curve, one precision-recall curve with the observed holdout prevalence reference, and one reliability diagram with the same 10 equal-width bins used for ECE. Include the frozen-threshold confusion matrix as counts. Do not tune presentation, binning, threshold, or model based on the resulting figures.

Report only aggregate metrics and plots. Do not save row-level predictions, raw holdout rows, identifiers, or claim-level explanations. Record model, metadata, split configuration, evaluator, protocol, and holdout SHA-256 values in the result provenance.

## Interpretation and stop rule

This is one retrospective evaluation on a historical dataset. Report limitations around temporal/domain shift, label quality, feature availability, subgroup power, and earlier development/model selection. Do not claim production readiness, modern-market validity, fraud proof, or automatic claim rejection. Do not use the holdout for further development. Any later analysis or model change requires a new independent dataset and a separately approved protocol.

## Reproduction

The exact evaluator and all protocol/model/config hashes are recorded in `FINAL_EVALUATION_FREEZE.json`. After freezing, run only:

```powershell
.\.venv\Scripts\python.exe scripts\run_final_evaluation.py
```

The script refuses to run if a frozen input hash has changed and writes aggregate outputs under `reports/final_evaluation/`.
