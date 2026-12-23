# Dissertation draft — InsureAI

## Proposed title

Leakage-Aware and Calibrated Machine Learning for Explainable Auto Insurance Claim Fraud Risk Assessment

## Abstract (draft)

This project studies a leakage-aware, calibrated machine-learning workflow for retrospective auto insurance fraud-risk assessment. A frozen XGBoost classifier with sigmoid calibration was evaluated using chronological development and holdout partitions. On the one-shot 1996 historical holdout (4,083 claims; 213 positive labels), average precision was 0.1065 and ROC AUC was 0.6597. At the previously frozen 0.0413937886823599 review threshold, recall was 89.67%, precision was 6.16%, the false-positive rate was 75.17%, and 75.92% of claims were flagged for human review. The result shows limited discrimination and a substantial review burden. SHAP is used to describe model behavior, while image evidence and registration OCR remain separate from tabular probabilities. Vehicle-damage, severity, and plate-localization models remain untrained because authorized datasets are unavailable. The system is a research prototype; it does not establish fraud and must not automatically reject claims.

## Chapter 1 — Problem and scope (draft)

Insurance fraud screening is a high-impact decision-support problem with asymmetric error costs. This project evaluates a historical binary classifier as a research aid for human review. The target is a recorded historical label, not a legal finding. No model output is proof of fraud, and the prototype cannot approve or reject a claim.

## Chapter 2 — Data and leakage control (draft)

The existing partition follows the source chronology: 1994 training, 1995 validation/model selection, and 1996 final holdout. Model fitting, calibration, and threshold selection were completed before the final holdout evaluation. The frozen prediction schema contains 23 predictors; identifiers, year, and excluded claim-process variables are not supplied to the model. The holdout was used once under `FINAL_EVALUATION_PROTOCOL.md`. Its results were not used to alter the model or threshold.

## Chapter 3 — Model and explainability (draft)

The evaluated candidate is the preserved XGBoost model with sigmoid calibration and threshold 0.0413937886823599. Risk tiers remain disabled. Calibrated-probability Permutation SHAP describes local model behavior; TreeSHAP is retained for raw-margin diagnostics. These explanations do not establish causation or fraud. Visual observations and OCR outputs are independent evidence channels and do not modify tabular predictions.

## Chapter 4 — Final evaluation results (draft)

The historical holdout contained 4,083 claims and 213 positive labels (5.2168%). Average precision was 0.106457 (95% row-bootstrap interval 0.082791–0.141863), ROC AUC was 0.659732 (0.622310–0.694740), Brier score was 0.048703 (0.042911–0.054398), and log loss was 0.198094 (0.180265–0.215857). Ten-bin ECE was 0.009334. Calibration intercept and slope were 1.6317 and 1.6555.

At the frozen threshold, 191 of 213 positive labels were flagged and 22 were missed. Of 3,870 genuine labels, 2,909 were flagged and 961 were not. Precision was 6.16% (bootstrap interval 5.34%–7.00%), recall was 89.67% (85.49%–93.65%), and the flagged workload was 75.92% (74.60%–77.22%). At 0.5, the model flagged no claims and missed all positive labels. The fixed threshold was not changed after evaluation.

## Chapter 5 — Limitations and ethics (draft)

The evaluation is one retrospective split of an old dataset. It cannot establish modern Indian-market performance, subgroup fairness, causal validity, or deployment readiness. Labels and historical feature availability may be uncertain. Precision is low and false positives are high, so the review burden is large. The small holdout does not establish every subgroup's behavior. The project does not infer ownership, damage timing, causation, or fraud from images or registration text. Model outputs require human review.

The planned CarDD permission is pending, and no authorized vehicle-damage or plate dataset is staged. Consequently, there are no actual damage-detection, severity-classification, or automatic plate-localization performance results. EasyOCR's only actual inference in this environment was a low-confidence, incorrect result on a synthetic crop. Gemini was not called because no API credential was configured. These are blockers, not missing results to be estimated.

## Draft conclusion

The frozen model demonstrates modest ranking signal on the historical holdout but an operationally poor precision/workload trade-off at its preselected threshold. This supports the conclusion that it is not suitable for automated claims decisions. The final holdout is closed to further development. Additional work requires authorized vehicle datasets, legitimate plate annotations and weights, approved Gemini credentials, and independent evaluation data before any broader claim can be made.

## Figures

The one-shot evaluation figures are generated artifacts, not recreated or stylized after review:

- [Final ROC curve](reports/final_evaluation/final_test_roc.png)
- [Final precision-recall curve](reports/final_evaluation/final_test_precision_recall.png)
- [Final reliability diagram](reports/final_evaluation/final_test_reliability.png)

The machine-readable aggregate results and bootstrap intervals are in `reports/final_evaluation/final_test_metrics.json`.
