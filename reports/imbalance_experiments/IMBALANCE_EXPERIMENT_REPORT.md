# Step 6 — Imbalance experiment report

## Scope and safeguards

This is a validation-only comparison of four classifiers and four imbalance
approaches. The four unweighted model pipelines are the previously saved Step 5
baselines; their validation metrics were reproduced from the existing local
artifacts. The additional 12 pipelines were fitted on 1994 training rows and
evaluated on the unchanged 1995 validation rows. The final-test file was not
opened. Every configuration uses the approved Step 4 23-feature allowlist;
`FraudFound`, `PolicyNumber`, and `Year` are not model predictors. The target
is used only as `y`, and `Year` is used only for the existing partition check.

The fixed classification threshold is 0.5. Average Precision is the primary
comparison measure; the precision-recall charts use the original validation
positive prevalence (0.0579)
as the no-skill reference. No calibration, threshold optimization, or
weighting-plus-resampling combination was performed.

## Training distributions

The original training counts were
5733 genuine-labelled
and 409 positive
examples. `sampling_ratio=0.5` means a target minority-to-majority count ratio
of approximately 1:2 after sampling. Integer counts may make an oversampled
ratio differ slightly from exactly 0.5.

| strategy | training_class_0_before | training_class_1_before | training_class_0_after | training_class_1_after |
| --- | --- | --- | --- | --- |
| Unweighted baseline | 5733 | 409 | 5733 | 409 |
| Class weighting | 5733 | 409 | 5733 | 409 |
| Random undersampling | 5733 | 409 | 818 | 409 |
| SMOTENC | 5733 | 409 | 5733 | 2866 |

Random undersampling discarded
4915
majority-class training rows. Those are historical examples no longer seen by
those model fits. SMOTENC adds synthetic minority feature rows; they are not
real claims and must never be treated as such.

## Class weighting and resampling

- Logistic Regression and Random Forest use `class_weight="balanced"`. The
  effective class weights are calculated from the training split only as
  `n_samples / (n_classes * class_count)`.
- XGBoost uses `scale_pos_weight = n_genuine / n_positive`, calculated from
  training labels only.
- LightGBM uses only `scale_pos_weight` with its other imbalance weighting
  options disabled.

Actual fitted weight settings, calculated from training labels only:

| model_id | weighting_parameter | class_0_weight | class_1_weight | scale_pos_weight |
| --- | --- | --- | --- | --- |
| logistic_regression__class_weight | class_weight | 0.5357 | 7.5086 | N/A |
| random_forest__class_weight | class_weight | 0.5357 | 7.5086 | N/A |
| xgboost__class_weight | scale_pos_weight | N/A | N/A | 14.0171 |
| lightgbm__class_weight | scale_pos_weight | N/A | N/A | 14.0171 |

- SMOTENC imputes missing values, scales numeric fields for neighbor-distance
  calculation, ordinal-encodes categorical fields, applies SMOTENC at the
  configured ratio, then one-hot encodes categories. The entire sequence is
  inside an `imblearn.pipeline.Pipeline`, so resampling occurs only during
  fit. Categorical values are checked against the training category codes.
- For future cross-validation, pass the complete pipeline to the CV routine;
  each fold will then fit its imputers, encoders, scaler, and sampler only on
  that fold's training portion.
- Random undersampling uses the same fixed ratio and training-only pipeline
  placement. Its removed row count is recorded in model metadata.

Weighting and resampling alter how the learner sees the class balance. They
can improve ranking or recall, but can also distort raw probability estimates;
these probabilities are **not calibrated**. Calibration is deferred to Step
7. SMOTENC can create unrealistic combinations across otherwise valid feature
values, so synthetic rows are a modeling device, not evidence about claims.

## Complete validation comparison

Precision and recall are both shown because a higher recall can come with more
false positives. A precision value of zero with `precision_defined=false`
means the model predicted no positives at threshold 0.5. Higher recall alone
does not establish better overall discrimination; compare it with Average
Precision and ROC-AUC.

| model_id | accuracy | balanced_accuracy | precision | precision_defined | recall | f1 | roc_auc | average_precision | brier_score | predicted_positive_count | actual_positive_detected | false_positive_count | training_duration_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| xgboost__unweighted | 0.9409 | 0.5041 | 0.2500 | True | 0.0100 | 0.0192 | 0.6004 | 0.0832 | 0.0578 | 12 | 3 | 9 | 0.6986 |
| lightgbm__unweighted | 0.9388 | 0.5076 | 0.2069 | True | 0.0199 | 0.0364 | 0.5914 | 0.0810 | 0.0588 | 29 | 6 | 23 | 0.2750 |
| random_forest__unweighted | 0.9421 | 0.5000 | 0.0000 | False | 0.0000 | 0.0000 | 0.6418 | 0.0803 | 0.0557 | 0 | 0 | 0 | 1.0069 |
| lightgbm__class_weight | 0.8258 | 0.5240 | 0.0770 | True | 0.1827 | 0.1084 | 0.5736 | 0.0782 | 0.1182 | 714 | 55 | 659 | 0.3302 |
| xgboost__class_weight | 0.7705 | 0.5321 | 0.0753 | True | 0.2625 | 0.1170 | 0.5825 | 0.0766 | 0.1418 | 1049 | 79 | 970 | 0.6721 |
| lightgbm__random_undersampling | 0.8021 | 0.5364 | 0.0817 | True | 0.2359 | 0.1214 | 0.6094 | 0.0747 | 0.1335 | 869 | 71 | 798 | 0.3226 |
| lightgbm__smotenc | 0.9295 | 0.5043 | 0.0886 | True | 0.0233 | 0.0368 | 0.5905 | 0.0741 | 0.0676 | 79 | 7 | 72 | 1.1814 |
| random_forest__random_undersampling | 0.8547 | 0.5035 | 0.0618 | True | 0.1063 | 0.0781 | 0.6351 | 0.0739 | 0.1177 | 518 | 32 | 486 | 0.7200 |
| random_forest__smotenc | 0.9247 | 0.4939 | 0.0213 | True | 0.0066 | 0.0101 | 0.6303 | 0.0729 | 0.0752 | 94 | 2 | 92 | 2.5793 |
| xgboost__smotenc | 0.9265 | 0.5011 | 0.0645 | True | 0.0199 | 0.0305 | 0.5978 | 0.0727 | 0.0716 | 93 | 6 | 87 | 1.6733 |
| random_forest__class_weight | 0.9061 | 0.4934 | 0.0394 | True | 0.0266 | 0.0317 | 0.6195 | 0.0725 | 0.0915 | 203 | 8 | 195 | 1.4000 |
| xgboost__random_undersampling | 0.8144 | 0.5258 | 0.0766 | True | 0.1993 | 0.1107 | 0.5941 | 0.0723 | 0.1276 | 783 | 60 | 723 | 0.5918 |
| logistic_regression__class_weight | 0.6849 | 0.5256 | 0.0674 | True | 0.3455 | 0.1127 | 0.5797 | 0.0721 | 0.1871 | 1544 | 104 | 1440 | 0.7208 |
| logistic_regression__unweighted | 0.9415 | 0.4997 | 0.0000 | True | 0.0000 | 0.0000 | 0.5963 | 0.0716 | 0.0580 | 3 | 0 | 3 | 0.5907 |
| logistic_regression__smotenc | 0.8308 | 0.5049 | 0.0621 | True | 0.1362 | 0.0853 | 0.5747 | 0.0667 | 0.1153 | 660 | 41 | 619 | 2.1647 |
| logistic_regression__random_undersampling | 0.8046 | 0.5019 | 0.0593 | True | 0.1595 | 0.0864 | 0.5811 | 0.0665 | 0.1309 | 810 | 48 | 762 | 0.1267 |
| dummy_majority_prior__dummy | 0.9421 | 0.5000 | 0.0000 | False | 0.0000 | 0.0000 | 0.5000 | 0.0579 | 0.0547 | 0 | 0 | 0 | 0.1000 |

### Confusion matrices

Each matrix is ordered as actual rows `[genuine (0), positive (1)]` and
predicted columns in the same order:

| model_id | confusion_matrix_actual_rows_predicted_columns |
| --- | --- |
| dummy_majority_prior__dummy | [[4894, 0], [301, 0]] |
| logistic_regression__unweighted | [[4891, 3], [301, 0]] |
| random_forest__unweighted | [[4894, 0], [301, 0]] |
| xgboost__unweighted | [[4885, 9], [298, 3]] |
| lightgbm__unweighted | [[4871, 23], [295, 6]] |
| logistic_regression__class_weight | [[3454, 1440], [197, 104]] |
| random_forest__class_weight | [[4699, 195], [293, 8]] |
| xgboost__class_weight | [[3924, 970], [222, 79]] |
| lightgbm__class_weight | [[4235, 659], [246, 55]] |
| logistic_regression__smotenc | [[4275, 619], [260, 41]] |
| random_forest__smotenc | [[4802, 92], [299, 2]] |
| xgboost__smotenc | [[4807, 87], [295, 6]] |
| lightgbm__smotenc | [[4822, 72], [294, 7]] |
| logistic_regression__random_undersampling | [[4132, 762], [253, 48]] |
| random_forest__random_undersampling | [[4408, 486], [269, 32]] |
| xgboost__random_undersampling | [[4171, 723], [241, 60]] |
| lightgbm__random_undersampling | [[4096, 798], [230, 71]] |

## Change versus each unweighted baseline

The deltas below are **variant minus its matching algorithm's unweighted
baseline**. A positive delta is an increase; for Brier score, negative is
better.

| model_id | delta_average_precision_vs_unweighted | delta_precision_vs_unweighted | delta_recall_vs_unweighted | delta_f1_vs_unweighted | delta_brier_score_vs_unweighted |
| --- | --- | --- | --- | --- | --- |
| xgboost__unweighted | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| lightgbm__unweighted | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| random_forest__unweighted | 0.0000 | N/A | 0.0000 | 0.0000 | 0.0000 |
| lightgbm__class_weight | -0.0028 | -0.1299 | 0.1628 | 0.0720 | 0.0594 |
| xgboost__class_weight | -0.0066 | -0.1747 | 0.2525 | 0.0979 | 0.0839 |
| lightgbm__random_undersampling | -0.0063 | -0.1252 | 0.2159 | 0.0850 | 0.0747 |
| lightgbm__smotenc | -0.0069 | -0.1183 | 0.0033 | 0.0005 | 0.0088 |
| random_forest__random_undersampling | -0.0064 | N/A | 0.1063 | 0.0781 | 0.0621 |
| random_forest__smotenc | -0.0074 | N/A | 0.0066 | 0.0101 | 0.0195 |
| xgboost__smotenc | -0.0105 | -0.1855 | 0.0100 | 0.0113 | 0.0138 |
| random_forest__class_weight | -0.0078 | N/A | 0.0266 | 0.0317 | 0.0358 |
| xgboost__random_undersampling | -0.0109 | -0.1734 | 0.1894 | 0.0915 | 0.0698 |
| logistic_regression__class_weight | 0.0006 | 0.0674 | 0.3455 | 0.1127 | 0.1291 |
| logistic_regression__unweighted | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| logistic_regression__smotenc | -0.0049 | 0.0621 | 0.1362 | 0.0853 | 0.0572 |
| logistic_regression__random_undersampling | -0.0051 | 0.0593 | 0.1595 | 0.0864 | 0.0728 |

### Best imbalance variant by algorithm

- **Logistic Regression:** best imbalance variant is Class weighting (AP 0.0721), improved by +0.0006 versus its unweighted baseline (AP 0.0716).
- **Random Forest:** best imbalance variant is Random undersampling (AP 0.0739), declined by -0.0064 versus its unweighted baseline (AP 0.0803).
- **XGBoost:** best imbalance variant is Class weighting (AP 0.0766), declined by -0.0066 versus its unweighted baseline (AP 0.0832).
- **LightGBM:** best imbalance variant is Class weighting (AP 0.0782), declined by -0.0028 versus its unweighted baseline (AP 0.0810).

## Candidates to carry into Step 7 calibration

These are the top three non-dummy configurations by validation Average
Precision, plus the most recall-oriented variant as a separate sensitivity
candidate. These are calibration candidates to investigate, not final-model
selections:

| model_id | average_precision | precision | recall | f1 | brier_score |
| --- | --- | --- | --- | --- | --- |
| xgboost__unweighted | 0.0832 | 0.2500 | 0.0100 | 0.0192 | 0.0578 |
| lightgbm__unweighted | 0.0810 | 0.2069 | 0.0199 | 0.0364 | 0.0588 |
| random_forest__unweighted | 0.0803 | 0.0000 | 0.0000 | 0.0000 | 0.0557 |
| logistic_regression__class_weight | 0.0721 | 0.0674 | 0.3455 | 0.1127 | 0.1871 |

Calibration candidates should be reviewed with their precision, recall,
confusion matrix, Brier score, subgroup risks, and temporal limitations—not
Average Precision alone. Repeatedly choosing configurations on the same 1995
validation set can overfit decisions to that set, making the apparent winner
look better than it may be on new data.

## Limitations

The benchmark has 15,420 historical records from 1994–1996, no claim amount,
no linked images, and uncertain label provenance. The temporal split is useful
for this historical experiment but cannot establish performance on current
or Indian insurance claims. Weak results may reflect limited predictors,
changes between years, label noise, or the feature-availability uncertainty
documented in the Step 4 matrix. A model score is not proof of fraud.

No final-test data, calibration, threshold selection, SHAP, multimodal
combination, or MLOps was used. Keep the 1996 partition sealed for a later,
single final evaluation after development decisions are locked.

## Outputs

- Full table: `experiment_comparison.csv`
- Machine-readable metrics and metadata: `metrics.json`
- Actual-output charts: `plots/`
- Complete experimental pipelines and per-model metadata:
  `artifacts/imbalance_experiments/`
