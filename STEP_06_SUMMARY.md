# Step 6 summary — Class imbalance handling and comparative experiments

## Step 4/5 implementation verification

- Reviewed [`STEP_04_SUMMARY.md`](./STEP_04_SUMMARY.md),
  [`STEP_05_SUMMARY.md`](./STEP_05_SUMMARY.md),
  [`BASELINE_MODEL_REPORT.md`](./reports/baseline_models/BASELINE_MODEL_REPORT.md),
  the 33-column [feature availability matrix](./FEATURE_AVAILABILITY_MATRIX.csv),
  and the Step 4/5 configurations.
- The approved 23 predictors are `Month`, `WeekOfMonth`, `DayOfWeek`, `Make`,
  `AccidentArea`, `DayOfWeekClaimed`, `MonthClaimed`,
  `WeekOfMonthClaimed`, `Sex`, `MaritalStatus`, `Age`, `VehicleCategory`,
  `VehiclePrice`, `Deductible`, `DriverRating`, `Days:Policy-Accident`,
  `Days:Policy-Claim`, `PastNumberOfClaims`, `AgeOfVehicle`,
  `AgeOfPolicyHolder`, `AgentType`, `NumberOfCars`, and `BasePolicy`.
  `FraudFound` is the target; `PolicyNumber` is an identifier; `Year` is
  split-only. None is used as a predictor.
- The chronological partitions remain 1994 training (6,142 rows; 5,733
  genuine, 409 positive), 1995 validation (5,195; 4,894 genuine, 301
  positive), and 1996 final test (4,083; 3,870 genuine, 213 positive).
- Recomputed validation metrics from all five saved Step 5 artifacts matched
  the saved baseline results. The new experiment reads the 1994 training and
  1995 validation splits only; the final-test path is absent from both configs
  and is rejected if added. No final-test features or labels were opened.
- Step 5's earlier suite was 31 passing tests. The final Step 6 suite now
  includes those tests plus the new imbalance-specific tests.

## Experimental design

The existing unweighted Logistic Regression, Random Forest, XGBoost, and
LightGBM pipelines are the four reference configurations. Twelve variants
were fitted with the same baseline hyperparameters: four weighted, four
SMOTENC, and four random-undersampling models. The majority-prior Dummy
classifier is an additional reference, for 17 comparison rows total.

- Logistic Regression and Random Forest use `class_weight="balanced"`.
- XGBoost and LightGBM each use only `scale_pos_weight`; LightGBM's
  `class_weight` and `is_unbalance` mechanisms are not also enabled.
- SMOTENC uses a predeclared 0.5 minority-to-majority target ratio. Five
  columns are numeric and 18 are categorical. Numeric values are imputed and
  scaled for neighbor distances; categorical values are imputed and
  ordinal-encoded before SMOTENC, then one-hot encoded after sampling.
- Random undersampling uses the same fixed ratio. Both samplers are inside an
  `imblearn.pipeline.Pipeline`, so preprocessing and sampling fit only on
  training data and are skipped at prediction time. Use the complete pipeline
  inside each future cross-validation fold.
- All variants use random seed 42, validation data is unchanged, and the
  threshold remains 0.5. No class weighting is combined with resampling.

## Actual training weights and sample counts

Weights came from the 1994 training labels only:

| Model(s) | Method | Actual values |
|---|---|---|
| Logistic Regression, Random Forest | `class_weight="balanced"` | genuine 0: **0.5357**; positive 1: **7.5086** |
| XGBoost | `scale_pos_weight` | **14.0171** (`5733 / 409`) |
| LightGBM | `scale_pos_weight` only | **14.0171** (`5733 / 409`) |

| Training strategy | Genuine before | Positive before | Genuine after | Positive after | Change |
|---|---:|---:|---:|---:|---|
| Unweighted / class weighting | 5,733 | 409 | 5,733 | 409 | Counts unchanged |
| SMOTENC | 5,733 | 409 | 5,733 | 2,866 | 2,457 synthetic positive rows generated |
| Random undersampling | 5,733 | 409 | 818 | 409 | 4,915 genuine rows removed |

The SMOTENC result is a discrete ratio of 2,866/5,733 (approximately 0.5).
Its categorical codes were checked against values observed in training.
Synthetic records are not real claims and may contain unrealistic
cross-feature combinations. Undersampling discards most genuine training
examples, which can remove useful information.

## Actual validation results

Average Precision (AP) is the primary ranking metric. Full results—including
accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, Brier score,
positive predictions, positives detected, false positives, duration,
confusion matrices, and deltas against each matching baseline—are in
[`experiment_comparison.csv`](./reports/imbalance_experiments/experiment_comparison.csv)
and [`IMBALANCE_EXPERIMENT_REPORT.md`](./reports/imbalance_experiments/IMBALANCE_EXPERIMENT_REPORT.md).

| Configuration | AP | Δ AP vs own baseline | Precision | Recall | F1 | Brier | Detected / FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| XGBoost — unweighted | **0.0832** | 0.0000 | 0.2500 | 0.0100 | 0.0192 | 0.0578 | 3 / 9 |
| LightGBM — unweighted | 0.0810 | 0.0000 | 0.2069 | 0.0199 | 0.0364 | 0.0588 | 6 / 23 |
| Random Forest — unweighted | 0.0803 | 0.0000 | N/A* | 0.0000 | 0.0000 | 0.0557 | 0 / 0 |
| LightGBM — class weight | 0.0782 | -0.0028 | 0.0770 | 0.1827 | 0.1084 | 0.1182 | 55 / 659 |
| XGBoost — class weight | 0.0766 | -0.0066 | 0.0753 | 0.2625 | 0.1170 | 0.1418 | 79 / 970 |
| LightGBM — undersampling | 0.0747 | -0.0063 | 0.0817 | 0.2359 | 0.1214 | 0.1335 | 71 / 798 |
| LightGBM — SMOTENC | 0.0741 | -0.0069 | 0.0886 | 0.0233 | 0.0368 | 0.0676 | 7 / 72 |
| Random Forest — undersampling | 0.0739 | -0.0064 | 0.0618 | 0.1063 | 0.0781 | 0.1177 | 32 / 486 |
| Random Forest — SMOTENC | 0.0729 | -0.0074 | 0.0213 | 0.0066 | 0.0101 | 0.0752 | 2 / 92 |
| XGBoost — SMOTENC | 0.0727 | -0.0105 | 0.0645 | 0.0199 | 0.0305 | 0.0716 | 6 / 87 |
| Random Forest — class weight | 0.0725 | -0.0078 | 0.0394 | 0.0266 | 0.0317 | 0.0915 | 8 / 195 |
| XGBoost — undersampling | 0.0723 | -0.0109 | 0.0766 | 0.1993 | 0.1107 | 0.1276 | 60 / 723 |
| Logistic Regression — class weight | 0.0721 | **+0.0006** | 0.0674 | **0.3455** | 0.1127 | 0.1871 | 104 / 1,440 |
| Logistic Regression — unweighted | 0.0716 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0580 | 0 / 3 |
| Logistic Regression — SMOTENC | 0.0667 | -0.0049 | 0.0621 | 0.1362 | 0.0853 | 0.1153 | 41 / 619 |
| Logistic Regression — undersampling | 0.0665 | -0.0051 | 0.0593 | 0.1595 | 0.0864 | 0.1309 | 48 / 762 |
| Dummy reference | 0.0579 | N/A | N/A* | 0.0000 | 0.0000 | **0.0547** | 0 / 0 |

`*` Precision is undefined when no positive labels are predicted. The full
report marks this as `precision_defined=false`; precision deltas versus the
Random Forest baseline are reported as N/A for the same reason.

Only Logistic Regression class weighting increased AP over its corresponding
unweighted baseline, and only slightly (+0.00055 before rounding). Other
imbalance variants reduced AP. Weighting and resampling substantially raised
recall in several models, but often produced many false positives and worse
Brier scores. Recall alone is not evidence of better overall ranking or
discrimination. No variant is calibrated; Brier score is not a calibration
certificate.

The validation prevalence is 5.794%. The top AP calibration shortlist is
unweighted XGBoost, LightGBM, and Random Forest; Logistic Regression with
balanced class weights is an additional recall-oriented sensitivity candidate
(104/301 detected, but 1,440 false positives and Brier 0.1871). These are
research candidates only, not a production selection. Reusing the same
validation set to choose among 16 configurations can overfit decisions to
that split.

## Files and outputs

- Added [`src/models/imbalance_strategies.py`](./src/models/imbalance_strategies.py),
  [`src/models/train_imbalance_experiments.py`](./src/models/train_imbalance_experiments.py),
  [`src/models/compare_experiments.py`](./src/models/compare_experiments.py),
  [`configs/imbalance_experiments.yaml`](./configs/imbalance_experiments.yaml),
  and [`tests/test_imbalance_experiments.py`](./tests/test_imbalance_experiments.py).
- Updated [`requirements.txt`](./requirements.txt) with imbalanced-learn and
  [`README.md`](./README.md) with setup and run instructions.
- Generated [`IMBALANCE_EXPERIMENT_REPORT.md`](./reports/imbalance_experiments/IMBALANCE_EXPERIMENT_REPORT.md),
  [`metrics.json`](./reports/imbalance_experiments/metrics.json),
  [`experiment_comparison.csv`](./reports/imbalance_experiments/experiment_comparison.csv),
  and 26 plots under `reports/imbalance_experiments/plots/`.
- Saved 12 fitted weighted/resampling pipelines and their JSON metadata under
  `artifacts/imbalance_experiments/`. Existing Step 5 artifacts remain under
  `artifacts/baseline_models/` and were not overwritten.
- Metadata records the training-split SHA-256 fingerprint, feature schema,
  seed, hyperparameters, class counts, strategy/weights, package versions,
  fit duration, and validation metrics.

## Reproducible PowerShell commands

From the project root:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.models.train_imbalance_experiments `
  --config .\configs\imbalance_experiments.yaml
.\.venv\Scripts\python.exe -m pytest -q
```

Because this workspace already has generated Step 6 outputs, add `--overwrite`
only after reviewing them to regenerate Step 6 artifacts and reports. The
baseline artifact directory is separate and is not changed by that flag.

## Testing and boundaries

- Final full suite: **44 passed, 0 failed**.
- The tests cover train-only weight calculations, both target sampling ratios,
  mixed-type categorical validity, deterministic sampling, no sampler calls
  during prediction, unchanged validation data, holdout-path rejection,
  target/identifier guards, serialization, and probability output shape.
- `imbalanced-learn` 0.14.2 was used with Python 3.12.10 and scikit-learn
  1.10.0. Pylance import resolution found no unresolved modules.
- Original data and Step 5 artifacts were preserved. No final-test evaluation,
  calibration, threshold optimization, SHAP, MLOps, or image/registration
  fusion was performed.

## Step 6 completion checklist

- [x] Verify Step 4/5 reports, features, chronological splits, artifacts, and
  existing tests.
- [x] Fit four class-weighted variants with weights from training labels only.
- [x] Fit four mixed-type SMOTENC variants and four undersampling variants at
  the predeclared ratio of 0.5, with resampling inside imbalanced-learn
  pipelines.
- [x] Compare all 16 classifier configurations plus the Dummy reference on
  the unchanged validation set at threshold 0.5.
- [x] Generate actual-result metrics, comparisons, confusion matrices, and
  requested plots.
- [x] Save Step 6 model pipelines and metadata without overwriting Step 5.
- [x] Run all existing and new tests.
- [x] Keep the 1996 final-test partition out of model development and
  evaluation.
- [x] Stop before Step 7 probability calibration.
