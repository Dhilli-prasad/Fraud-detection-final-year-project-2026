# Baseline model report

## Scope and safeguards

These are experimental baselines evaluated on the 1995 validation split. They are not calibrated production models and do not establish that a claim is fraudulent. The 1996 final-test file was not opened by the training program.

- Training rows: 6,142 from [1994].
- Validation rows: 5,195 from [1995].
- Validation fraud-positive prevalence: 5.7940%.
- Fixed classification threshold: 0.50; it was not optimized.
- Random seed: 42.
- Positive-class probability is explicitly selected for `FraudFound = 1`.
- No class weighting, resampling, calibration, or model tuning was used.
- Average Precision is the primary comparison metric because the labels are imbalanced.

## Step 4 feature set

The approved 23-column feature allowlist was used for every model. `PolicyNumber` and `FraudFound` were not included in transformer inputs; `Year` was used only to verify the split.

```text
Month, WeekOfMonth, DayOfWeek, Make, AccidentArea, DayOfWeekClaimed, MonthClaimed, WeekOfMonthClaimed, Sex, MaritalStatus, Age, VehicleCategory, VehiclePrice, Deductible, DriverRating, Days:Policy-Accident, Days:Policy-Claim, PastNumberOfClaims, AgeOfVehicle, AgeOfPolicyHolder, AgentType, NumberOfCars, BasePolicy
```

## Validation comparison

| Model Name | Accuracy | Balanced Accuracy | Precision | Recall | F1-score | ROC-AUC | Average Precision | Brier Score | Training Duration (seconds) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| XGBoost | 0.9409 | 0.5041 | 0.2500 | 0.0100 | 0.0192 | 0.6004 | 0.0832 | 0.0578 | 0.6986 |
| LightGBM | 0.9388 | 0.5076 | 0.2069 | 0.0199 | 0.0364 | 0.5914 | 0.0810 | 0.0588 | 0.2750 |
| Random Forest | 0.9421 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.6418 | 0.0803 | 0.0557 | 1.0069 |
| Logistic Regression | 0.9415 | 0.4997 | 0.0000 | 0.0000 | 0.0000 | 0.5963 | 0.0716 | 0.0580 | 0.5907 |
| Dummy Majority Prior | 0.9421 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.0579 | 0.0547 | 0.1000 |

Higher Average Precision is the primary ranking criterion. The highest validation Average Precision is **XGBoost** (0.0832); this is a candidate for further research, not a production-model selection.

Highest recall at the fixed threshold: **LightGBM** (0.0199). Lowest Brier score: **Dummy Majority Prior** (0.0547).

Precision describes how many claims flagged positive were actually positive in this labeled validation set; recall describes how many positive labels the model found. Increasing recall can also increase false positives. The Brier score summarizes probability error, with lower values better; it is not a calibration guarantee.

## Confusion matrices at threshold 0.5

Rows are actual classes and columns are predicted classes; the order is `[genuine (0), fraud-positive (1)]`.

### Dummy Majority Prior

| | Predicted genuine | Predicted fraud-positive |
|---|---:|---:|
| Actual genuine | 4894 | 0 |
| Actual fraud-positive | 301 | 0 |

No positive claims were predicted. Precision is mathematically undefined; the metrics record it as 0 with `precision_defined=false`.

### Logistic Regression

| | Predicted genuine | Predicted fraud-positive |
|---|---:|---:|
| Actual genuine | 4891 | 3 |
| Actual fraud-positive | 301 | 0 |

### Random Forest

| | Predicted genuine | Predicted fraud-positive |
|---|---:|---:|
| Actual genuine | 4894 | 0 |
| Actual fraud-positive | 301 | 0 |

No positive claims were predicted. Precision is mathematically undefined; the metrics record it as 0 with `precision_defined=false`.

### XGBoost

| | Predicted genuine | Predicted fraud-positive |
|---|---:|---:|
| Actual genuine | 4885 | 9 |
| Actual fraud-positive | 298 | 3 |

### LightGBM

| | Predicted genuine | Predicted fraud-positive |
|---|---:|---:|
| Actual genuine | 4871 | 23 |
| Actual fraud-positive | 295 | 6 |

## Beginner's guide to the algorithms

- **Dummy Majority Prior:** always predicts the majority class, while reporting the training class prevalence as its probability. This is a simple reference, not a learning model.
- **Logistic Regression:** learns a weighted linear combination of features and converts it to a probability. It is a useful, relatively simple baseline.
- **Random Forest:** averages many decision trees trained on different samples/features. It can model nonlinear patterns but is less directly interpretable than a single tree.
- **XGBoost:** builds trees sequentially, with later trees correcting earlier errors.
- **LightGBM:** also builds boosted trees, using a fast, leaf-wise growth strategy.

## Baseline hyperparameters

- **Dummy Majority Prior:** `{"random_state": 42, "strategy": "prior"}`.
- **Logistic Regression:** `{"alpha": 1.0, "max_iter": 2000, "random_state": 42, "solver": "newton-cd"}`.
- **Random Forest:** `{"max_features": "sqrt", "min_samples_leaf": 2, "n_estimators": 300, "n_jobs": -1, "random_state": 42}`.
- **XGBoost:** `{"colsample_bytree": 0.8, "eval_metric": "logloss", "learning_rate": 0.05, "max_depth": 4, "n_estimators": 300, "n_jobs": -1, "objective": "binary:logistic", "random_state": 42, "subsample": 0.8, "tree_method": "hist", "verbosity": 0}`.
- **LightGBM:** `{"colsample_bytree": 0.8, "learning_rate": 0.05, "max_depth": -1, "min_child_samples": 20, "n_estimators": 300, "n_jobs": -1, "num_leaves": 15, "random_state": 42, "subsample": 0.8, "subsample_freq": 1, "verbosity": -1}`.

## Metrics in plain language

- **Accuracy:** fraction of all validation claims classified correctly. It can look high when genuine claims dominate.
- **Balanced accuracy:** average recall for genuine and positive classes, giving both classes equal importance.
- **Precision:** among claims predicted positive, the fraction with a positive dataset label.
- **Recall:** among positive dataset labels, the fraction detected.
- **F1-score:** harmonic balance of precision and recall.
- **ROC-AUC:** measures how well positive claims are ranked above genuine claims across thresholds.
- **Average Precision:** summarizes the precision-recall ranking; this is the primary metric for this imbalanced dataset.
- **Brier score:** mean squared error of the predicted positive probabilities; lower is better, but calibration still requires separate assessment.

The precision-recall plot includes the validation positive-class prevalence (0.0579) as its no-skill reference. The ROC and precision-recall plots are ranking views; only the confusion matrices and threshold metrics use the fixed 0.5 cutoff.

## Limitations and next experiments

This benchmark has 15,420 historical records from 1994–1996, a genuine-to-positive ratio near 15.71:1, no claim amount, and no linked vehicle images. Its label provenance and decision-time feature availability are not authoritative. These validation results do not establish performance on current or Indian insurance claims.

Before proceeding, review score distributions, error costs, subgroup fairness, and temporal drift. Any later calibration or threshold work must use training/validation data only; preserve the 1996 final test for a single evaluation after the development decisions are locked. Do not combine damage/OCR findings with these fraud scores.

## Generated plots

Plots are under `plots/`: per-model confusion matrices, combined ROC and precision-recall curves, the Average Precision comparison, and validation probability distributions. All are generated from validation model outputs.
