# Decision threshold selection report

## Scope and leakage safeguards

Only the 1995 validation CSV was opened. The 1996 final-test path was not configured or loaded. Four already-fitted Step 5/6 pipelines were verified and frozen; only calibration mappings were fitted. Preprocessing was not refitted and no data were resampled.

Step 5 validation metrics and all 12 Step 6 artifact metrics/confusion matrices were reproduced. Random undersampling used 818 genuine and 409 positive training records, correcting the earlier incomplete `818 / 40` note. Weighting metadata and sampling counts came from training only. Logistic Regression and Random Forest used class weights 0.5357 (genuine) and 7.5086 (positive); XGBoost and LightGBM used `scale_pos_weight=14.0171`.

Verified Step 5 validation metrics:

| model_id | accuracy | balanced_accuracy | precision | recall | f1 | average_precision | roc_auc | brier_score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| xgboost | 0.94090 | 0.50406 | 0.25000 | 0.00997 | 0.01917 | 0.08320 | 0.60036 | 0.05781 |
| lightgbm | 0.93879 | 0.50762 | 0.20690 | 0.01993 | 0.03636 | 0.08096 | 0.59136 | 0.05882 |
| random_forest | 0.94206 | 0.50000 | 0.00000 | 0.00000 | 0.00000 | 0.08032 | 0.64178 | 0.05565 |
| logistic_regression | 0.94148 | 0.49969 | 0.00000 | 0.00000 | 0.00000 | 0.07157 | 0.59627 | 0.05802 |

Verified Step 6 class-weighting/resampling variants:

| model_id | Average Precision | Brier Score | training_class_counts_after | sampling_ratio | synthetic_sample_count | removed_sample_count |
| --- | --- | --- | --- | --- | --- | --- |
| xgboost__class_weight | 0.07656 | 0.14175 | {'0': 5733, '1': 409} | N/A | 0 | 0 |
| xgboost__smotenc | 0.07267 | 0.07160 | {'0': 5733, '1': 2866} | 0.50000 | 2457 | 0 |
| xgboost__random_undersampling | 0.07228 | 0.12761 | {'0': 818, '1': 409} | 0.50000 | 0 | 4915 |
| lightgbm__class_weight | 0.07821 | 0.11819 | {'0': 5733, '1': 409} | N/A | 0 | 0 |
| lightgbm__smotenc | 0.07406 | 0.06765 | {'0': 5733, '1': 2866} | 0.50000 | 2457 | 0 |
| lightgbm__random_undersampling | 0.07467 | 0.13352 | {'0': 818, '1': 409} | 0.50000 | 0 | 4915 |
| random_forest__class_weight | 0.07249 | 0.09149 | {'0': 5733, '1': 409} | N/A | 0 | 0 |
| random_forest__smotenc | 0.07291 | 0.07518 | {'0': 5733, '1': 2866} | 0.50000 | 2457 | 0 |
| random_forest__random_undersampling | 0.07390 | 0.11771 | {'0': 818, '1': 409} | 0.50000 | 0 | 4915 |
| logistic_regression__class_weight | 0.07212 | 0.18711 | {'0': 5733, '1': 409} | N/A | 0 | 0 |
| logistic_regression__smotenc | 0.06671 | 0.11526 | {'0': 5733, '1': 2866} | 0.50000 | 2457 | 0 |
| logistic_regression__random_undersampling | 0.06649 | 0.13086 | {'0': 818, '1': 409} | 0.50000 | 0 | 4915 |

The original 1995 validation split had already informed model selection. Splitting it now reduces within-experiment reuse, but these subsets are not independent of earlier decisions and cannot replace a fresh external dataset.

Stratified split seed: 42. No reliable row-level timestamp exists in the approved schema, so chronological sub-splitting within 1995 was not possible. Identifiers are zero-based source-row ordinals, not `PolicyNumber` and not model features.

| subset | records | genuine_0 | fraud_positive_1 | source_row_ordinal_sha256 |
| --- | --- | --- | --- | --- |
| calibration_fit | 2078 | 1958 | 120 | e554a8b6856690436514e780d83a8e9a3575c7a996724421cf24a622e91cc16c |
| selection | 1558 | 1468 | 90 | e6c3d47b422cb5817a0823f08374b25c4bb83dc5000ffb27510e6a2b1b67c860 |
| development_evaluation | 1559 | 1468 | 91 | d02e2ad570daa7f1b09fb9ac2f27edcf063ff09e98b3249b235c83aec07cf00a |

## Threshold strategies on selection subset

Tie-breaking was fixed before evaluation: maximize the stated metric, then prefer greater threshold (lower review workload); constrained strategies maximize the secondary metric and then prefer greater threshold. The budget strategy selects the closest available review fraction and resolves ties toward the greater threshold.

| strategy | feasible | threshold | precision | precision_defined | recall | f1 | f2 | specificity | balanced_accuracy | false_positive_rate | false_negative_rate | true_positives | true_negatives | claims_flagged_percent | budget_gap_percentage_points | false_positives | false_negatives | false_positives_per_1000 | reason |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A_default_0_5 | True | 0.50000 | 0.00000 | False | 0.00000 | 0.00000 | 0.00000 | 1.00000 | 0.50000 | 0.00000 | 1.00000 | 0.00000 | 1468.00000 | 0.00000 | N/A | 0.00000 | 90.00000 | 0.00000 |  |
| B_maximize_f1 | True | 0.07368 | 0.08621 | True | 0.33333 | 0.13699 | 0.21186 | 0.78338 | 0.55836 | 0.21662 | 0.66667 | 30.00000 | 1150.00000 | 22.33633 | N/A | 318.00000 | 60.00000 | 204.10783 |  |
| C_maximize_f2 | True | 0.04139 | 0.06807 | True | 0.90000 | 0.12656 | 0.26129 | 0.24455 | 0.57228 | 0.75545 | 0.10000 | 81.00000 | 359.00000 | 76.37997 | N/A | 1109.00000 | 9.00000 | 711.81001 |  |
| D_maximize_balanced_accuracy | True | 0.05068 | 0.07368 | True | 0.70000 | 0.13333 | 0.25926 | 0.46049 | 0.58025 | 0.53951 | 0.30000 | 63.00000 | 676.00000 | 54.87805 | N/A | 792.00000 | 27.00000 | 508.34403 |  |
| E_recall_at_least_70_percent | True | 0.05068 | 0.07368 | True | 0.70000 | 0.13333 | 0.25926 | 0.46049 | 0.58025 | 0.53951 | 0.30000 | 63.00000 | 676.00000 | 54.87805 | N/A | 792.00000 | 27.00000 | 508.34403 |  |
| F_precision_at_least_20_percent | False | N/A | N/A | False | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | No selection threshold achieved precision >= 20%. |
| G_nearest_10_percent_investigation_budget | True | 0.08301 | 0.07051 | True | 0.12222 | 0.08943 | 0.10659 | 0.90123 | 0.51172 | 0.09877 | 0.87778 | 11.00000 | 1323.00000 | 10.01284 | 0.01284 | 145.00000 | 79.00000 | 93.06804 |  |

A threshold is a probability cutoff for recommending human review, not a boundary between fraud and genuine claims. F1 balances precision and recall; F2 gives recall greater weight, so it can flag more claims and increase investigator workload. Specificity is the share of genuine claims not flagged; balanced accuracy averages recall and specificity. False-positive and false-negative rates show the corresponding error fractions.

The selected F2 operating point uses threshold 0.041394. On the selection subset it has precision 6.81%, recall 90.00%, and flags 76.38% of records.

Hypothetical cost scenarios use relative units only: FP cost 1 and FN cost 1, 5, 10, or 20. Total relative cost is `FP_count * 1 + FN_count * FN_cost_ratio`; these are illustrative units, not financial estimates or verified insurance costs.

The nearest 10% budget point flags 10.01% of selection claims. This is approximate; ties in predicted scores can prevent an exact claim count.

| false_positive_to_false_negative_cost_ratio | threshold | false_positive_count | false_negative_count | relative_total_cost_units | workload_percent |
| --- | --- | --- | --- | --- | --- |
| 1:1 | 1.00000 | 0 | 90 | 90 | 0.00000 |
| 1:5 | 0.10430 | 9 | 88 | 449 | 0.70603 |
| 1:10 | 0.09389 | 43 | 84 | 883 | 3.14506 |
| 1:20 | 0.04139 | 1109 | 9 | 1289 | 76.37997 |

## Frozen development-evaluation subset

This evaluation subset was not used for calibrator or threshold selection. Results are a one-time development check; selection was not revised after seeing these values.

| Brier score | Brier skill vs dummy | Log loss | ECE | Average Precision | ROC-AUC | Threshold | Precision | Recall | F1 | F2 | Specificity | Balanced accuracy | FP / 1000 | TP | FP | TN | FN | Claims flagged % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.05452 | 0.00930 | 0.21802 | 0.00111 | 0.09302 | 0.61110 | 0.04139 | 0.07039 | 0.90110 | 0.13057 | 0.26815 | 0.26226 | 0.58168 | 694.67607 | 82 | 1083 | 385 | 9 | 74.72739 |

At threshold 0.5 the development-evaluation confusion matrix is `1468, 0; 91, 0`. At the frozen F2 threshold it is `385, 1083; 9, 82` (rows are actual 0/1; columns are predicted 0/1).

## Risk categories

The 20% precision target was infeasible, so a data-derived high-risk boundary could not be established. Retain continuous probability and binary review recommendation only.

No risk-category boundaries were supported; retain continuous risk probabilities and binary review recommendation only.

## Limitations

The 20% precision target was infeasible on the selection subset. The F2 threshold achieves higher recall at a very large review workload and low precision, so no reliable deployment candidate has been established. The dataset includes demographic/proxy-sensitive fields; subgroup error rates and fairness were not validated. Human review, fairness analysis, and policy/legal review would be required before operational use. A score is not proof of fraud and must never automatically reject a claim.

## Reproducible PowerShell commands

```powershell
.\.venv\Scripts\python.exe -m src.models.train_calibrators `
  --config .\configs\calibration.yaml `
  --threshold-config .\configs\threshold_selection.yaml `
  --risk-config .\configs\risk_classification.yaml
.\.venv\Scripts\python.exe -m pytest -q
```
