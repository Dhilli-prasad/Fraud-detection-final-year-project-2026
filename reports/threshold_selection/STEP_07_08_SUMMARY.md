# Probability calibration report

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


## Calibration comparison

The calibration-fitting rows were used only to fit sigmoid or isotonic mappings around frozen 1994-trained models. All metrics below use the selection subset. Lower Brier score, log loss, and ECE are better; positive Brier skill means improvement over the constant training-prior dummy. ECE uses 10 equal-width probability bins; per-bin counts and rates are in `calibration_bins.csv`.

| model_id | display_name | calibration_method | brier_score | brier_skill_score_vs_dummy | dummy_brier_score | log_loss | expected_calibration_error | mean_predicted_probability | observed_positive_prevalence | average_precision | roc_auc | precision_at_0_5 | recall_at_0_5 | f1_at_0_5 | predicted_positive_count_at_0_5 | calibration_intercept | calibration_slope | calibration_duration_seconds | brier_delta_vs_dummy | log_loss_delta_vs_dummy | average_precision_delta_vs_dummy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| random_forest__isotonic | Random Forest (unweighted) | isotonic | 0.05368 | 0.01518 | 0.05451 | 0.25142 | 0.00097 | 0.05848 | 0.05777 | 0.07675 | 0.62664 | 0.00000 | 0.00000 | 0.00000 | 0 | -2.71791 | 0.02141 | 0.94432 | -0.00083 | 0.02999 | 0.01899 |
| random_forest__sigmoid | Random Forest (unweighted) | sigmoid | 0.05387 | 0.01170 | 0.05451 | 0.22153 | 0.00525 | 0.05781 | 0.05777 | 0.07816 | 0.63439 | 0.00000 | 0.00000 | 0.00000 | 0 | -1.64858 | 0.39824 | 1.09887 | -0.00064 | 0.00010 | 0.02040 |
| xgboost__sigmoid | XGBoost (unweighted) | sigmoid | 0.05421 | 0.00542 | 0.05451 | 0.21841 | 0.00041 | 0.05735 | 0.05777 | 0.07618 | 0.58791 | 0.00000 | 0.00000 | 0.00000 | 0 | -0.41605 | 0.84609 | 0.38215 | -0.00030 | -0.00302 | 0.01841 |
| lightgbm__sigmoid | LightGBM (unweighted) | sigmoid | 0.05421 | 0.00541 | 0.05451 | 0.21861 | 0.00115 | 0.05731 | 0.05777 | 0.07647 | 0.58427 | 0.00000 | 0.00000 | 0.00000 | 0 | -0.17444 | 0.93382 | 0.38557 | -0.00030 | -0.00282 | 0.01871 |
| logistic_regression_class_weight__sigmoid | Logistic Regression (class weighted) | sigmoid | 0.05425 | 0.00471 | 0.05451 | 0.21879 | 0.00002 | 0.05775 | 0.05777 | 0.06743 | 0.57630 | 0.00000 | 0.00000 | 0.00000 | 0 | 0.41086 | 1.14859 | 0.15911 | -0.00026 | -0.00264 | 0.00966 |
| logistic_regression_class_weight__isotonic | Logistic Regression (class weighted) | isotonic | 0.05432 | 0.00342 | 0.05451 | 0.21945 | 0.00008 | 0.05768 | 0.05777 | 0.06748 | 0.57314 | 0.00000 | 0.00000 | 0.00000 | 0 | -0.98198 | 0.64220 | 0.15748 | -0.00019 | -0.00198 | 0.00971 |
| dummy_majority_prior__training_prior | Training-prior Dummy | none | 0.05451 | 0.00000 | 0.05451 | 0.22143 | 0.00882 | 0.06659 | 0.05777 | 0.05777 | 0.50000 | 0.00000 | 0.00000 | 0.00000 | 0 | -0.01901 | 1.05020 | 0.00000 | 0.00000 | 0.00000 | 0.00000 |
| lightgbm__isotonic | LightGBM (unweighted) | isotonic | 0.05499 | -0.00882 | 0.05451 | 0.22161 | 0.00302 | 0.05765 | 0.05777 | 0.06911 | 0.57660 | 0.00000 | 0.00000 | 0.00000 | 2 | -1.72457 | 0.37314 | 0.36210 | 0.00048 | 0.00018 | 0.01135 |
| xgboost__isotonic | XGBoost (unweighted) | isotonic | 0.05501 | -0.00916 | 0.05451 | 0.24121 | 0.00183 | 0.05800 | 0.05777 | 0.07086 | 0.57629 | 0.00000 | 0.00000 | 0.00000 | 2 | -2.61223 | 0.06025 | 0.35217 | 0.00050 | 0.01977 | 0.01310 |
| random_forest__uncalibrated | Random Forest (unweighted) | uncalibrated | 0.05549 | -0.01806 | 0.05451 | 0.24146 | 0.02491 | 0.06041 | 0.05777 | 0.07816 | 0.63439 | 0.00000 | 0.00000 | 0.00000 | 0 | -2.26455 | 0.16230 | 0.00000 | 0.00098 | 0.02003 | 0.02040 |
| xgboost__uncalibrated | XGBoost (unweighted) | uncalibrated | 0.05778 | -0.06004 | 0.05451 | 0.25267 | 0.04271 | 0.05168 | 0.05777 | 0.07618 | 0.58791 | 0.00000 | 0.00000 | 0.00000 | 2 | -2.09639 | 0.19145 | 0.00000 | 0.00327 | 0.03124 | 0.01841 |
| lightgbm__uncalibrated | LightGBM (unweighted) | uncalibrated | 0.05857 | -0.07452 | 0.05451 | 0.26360 | 0.03956 | 0.04693 | 0.05777 | 0.07647 | 0.58427 | 0.25000 | 0.01111 | 0.02128 | 4 | -2.13559 | 0.16842 | 0.00000 | 0.00406 | 0.04217 | 0.01871 |
| logistic_regression_class_weight__uncalibrated | Logistic Regression (class weighted) | uncalibrated | 0.18594 | -2.41135 | 0.05451 | 0.53979 | 0.25999 | 0.31776 | 0.05777 | 0.06743 | 0.57630 | 0.06479 | 0.33333 | 0.10850 | 463 | -2.62801 | 0.15387 | 0.00000 | 0.13144 | 0.31836 | 0.00966 |

## Metrics explained

Sigmoid (Platt) calibration fits a smooth logistic curve that maps the frozen model's scores to probabilities. Isotonic calibration learns a more flexible non-decreasing mapping; it can overfit, especially with only 120 positive calibration examples.

Brier score is the average squared difference between predicted probability and observed 0/1 outcome; lower is better. Brier skill is `1 - model Brier / dummy Brier`, so positive values beat the training-prior dummy on this subset. Log Loss measures probability error and penalizes confident wrong predictions more heavily. ECE is the sample-weighted difference between average predicted probability and observed positive rate across 10 equal-width bins; `calibration_bins.csv` records the count in each bin.

Average Precision summarizes how well high scores rank positive labels; the dummy reference equals the observed subset prevalence. ROC-AUC measures ranking separation between positive and genuine labels (0.5 is no ranking skill). Calibration intercept and slope are ideally 0 and 1, respectively. These metrics describe this sample, not future performance.

Selection rule: Lowest selection-subset Brier score among calibrated configurations with Average Precision at least the training-prior dummy, positive Brier skill, and Log Loss below the dummy; if none qualify, the lowest Brier configuration is retained only as a research candidate.. Provisional research configuration: `xgboost__sigmoid` (sigmoid).

Isotonic calibration is flexible and may overfit with relatively few positive examples. Calibration changes probability quality, not necessarily ranking; discrimination metrics are reported separately.

Brier score is the primary probability-quality comparison. Log loss penalizes confident mistakes more strongly. ECE and reliability diagrams are supplementary diagnostics, not guarantees of future calibration.

## Limitations

The 1995 data were previously used for model selection, so these internal subsets are not independent. The historical data have uncertain labels and limited features; results do not establish modern or Indian-market performance.

## Reproducible PowerShell commands

```powershell
.\.venv\Scripts\python.exe -m src.models.train_calibrators `
  --config .\configs\calibration.yaml `
  --threshold-config .\configs\threshold_selection.yaml `
  --risk-config .\configs\risk_classification.yaml
.\.venv\Scripts\python.exe -m pytest -q
```

---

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
