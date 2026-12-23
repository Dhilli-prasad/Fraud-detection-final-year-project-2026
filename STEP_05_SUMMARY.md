# Step 5 summary — Baseline model development and validation

## Step 4 verification completed before training

- The user-specified path `datasets/raw/insurance_claims/carclaims.csv` is
  absent. The actual extracted CSV is
  `datasets/processed/insurance_claims/carclaims.csv`; its bytes match the
  `carclaims.csv` member of the preserved original ZIP archive under
  `datasets/raw/insurance_claims/`.
- The source has 15,420 rows, 33 columns, and `FraudFound` labels: 14,497
  `No` and 923 `Yes`. The separate cleaned data encodes these as 0 and 1.
- The availability matrix covers all 33 columns; the configured conservative
  feature set contains 23 predictors. `PolicyNumber`, `FraudFound`, and
  `Year` are not model inputs. `Year` is used only to verify partitions.
- Training and validation contain 6,142/5,195 rows with 409/301 positive
  labels. The 4,083-row 1996 final-test partition has 213 positive labels.
  The split order is 1994 train, 1995 validation, 1996 final test.
- The model loader reads only the training and validation paths and uses an
  explicit allowlist. It rejects final-test/holdout paths, does not read
  `PolicyNumber`, and has no final-test path in its configuration.
- Each classifier pipeline and the dummy reference were fitted on 1994
  training features only and transformed validation features to the same
  119-column schema. The training program never opened or transformed the
  final-test file. The
  separate Step 4 integrity verification inspected only IDs/year/target
  columns to confirm partition counts and disjointness.
- Existing Step 4 tests passed before training: **18 passed, 0 failed**.

## Models and actual validation results

Five pipelines were fitted on 1994 training data: the four requested
classifiers plus a majority-prior `DummyClassifier`. Each used the same
23-feature allowlist and the same 0.5 threshold. No class weights, sampling,
threshold tuning, or calibration were used. Positive-class probabilities were
selected by the explicit class label `1`.

| Model | Accuracy | Balanced accuracy | Precision | Recall | F1 | ROC-AUC | Average Precision | Brier | Fit seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dummy Majority Prior | 0.9421 | 0.5000 | 0.0000* | 0.0000 | 0.0000 | 0.5000 | 0.0579 | 0.0547 | 0.10 |
| Logistic Regression | 0.9415 | 0.4997 | 0.0000 | 0.0000 | 0.0000 | 0.5963 | 0.0716 | 0.0580 | 0.59 |
| Random Forest | 0.9421 | 0.5000 | 0.0000* | 0.0000 | 0.0000 | 0.6418 | 0.0803 | 0.0557 | 1.01 |
| XGBoost | 0.9409 | 0.5041 | 0.2500 | 0.0100 | 0.0192 | 0.6004 | **0.0832** | 0.0578 | 0.70 |
| LightGBM | 0.9388 | 0.5076 | 0.2069 | 0.0199 | 0.0364 | 0.5914 | 0.0810 | 0.0588 | 0.27 |

`*` No positive labels were predicted at 0.5, so precision is mathematically
undefined. The metric output records it as 0 with `precision_defined=false`.
The validation positive prevalence is 5.794%; the precision-recall plots show
this as the no-skill reference. Average Precision, rather than accuracy, is
the primary comparison because of the roughly 15.71:1 class imbalance.

**Best baseline candidate by validation Average Precision: XGBoost (0.0832).**
This is only a comparison result, not a production-model selection. Its
threshold-0.5 confusion matrix is `[[4885, 9], [298, 3]]`: it identified 3 of
301 positive labels. LightGBM identified 6 of 301 (recall 1.99%) at the cost
of 23 false positives. Logistic Regression and Random Forest found no
positive labels at the fixed threshold. The approximately 94% accuracy is
misleading on its own: the majority-class dummy achieves 94.21% while finding
no positive labels.

Lower Brier score means smaller squared probability errors on this validation
set; it does not prove a model is calibrated. The dummy baseline has the
lowest Brier score (0.0547), while XGBoost has the highest Average Precision.
That difference is one reason not to choose a model using a single metric.

### Confusion matrices

Rows are actual classes `[genuine, positive]`; columns are predictions in the
same order:

| Model | Matrix |
|---|---|
| Dummy Majority Prior | `[[4894, 0], [301, 0]]` |
| Logistic Regression | `[[4891, 3], [301, 0]]` |
| Random Forest | `[[4894, 0], [301, 0]]` |
| XGBoost | `[[4885, 9], [298, 3]]` |
| LightGBM | `[[4871, 23], [295, 6]]` |

## Artifacts and reports

- Detailed, beginner-friendly validation analysis:
  `reports/baseline_models/BASELINE_MODEL_REPORT.md`
- Metrics and confusion-matrix JSON:
  `reports/baseline_models/metrics.json`
- Comparison table:
  `reports/baseline_models/model_comparison.csv`
- Nine validation plots under `reports/baseline_models/plots/`: five
  confusion matrices, combined ROC and precision-recall curves, Average
  Precision comparison, and validation probability distributions.
- Five fitted Joblib pipelines and per-model JSON metadata under
  `artifacts/baseline_models/`. Each metadata file records algorithm and
  parameters, input/transformed feature schema, training/validation split
  information, training-split SHA-256 fingerprint, seed, library versions,
  duration, and validation metrics.
- The pipelines are explicitly marked
  `experimental_baseline_not_calibrated_production`. The final test partition
  was not used for training or validation and remains sealed.

## Implementation and dependencies

Created `src/models/` with model construction, validation evaluation, local
artifact serialization, validation visualizations, and the train-only
orchestrator. Added `configs/baseline_models.yaml` and
`tests/test_baseline_models.py`; updated `requirements.txt` and `README.md`.
The current environment used Python 3.12.10, scikit-learn 1.10.0, XGBoost
3.5.0, LightGBM 4.7.0, and Joblib 1.6.0.

Logistic Regression uses `alpha=1.0`, `newton-cd`, and `max_iter=2000`.
Random Forest uses 300 trees, square-root feature sampling, and
`min_samples_leaf=2`. XGBoost uses 300 trees, depth 4, learning rate 0.05,
and 0.8 row/column sampling. LightGBM uses 300 trees, 15 leaves, learning
rate 0.05, and 0.8 row/column sampling. All stochastic estimators use seed
42. No class weighting or resampling parameters were set.

## Reproducible PowerShell commands

Run from the project root:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.models.train_baselines `
  --config .\configs\baseline_models.yaml
.\.venv\Scripts\python.exe -m pytest -q
```

The training command refuses to overwrite a non-empty artifact/report folder.
After reviewing existing outputs, pass `--overwrite` to intentionally
regenerate them.

## Tests and scope boundaries

Final full suite: **31 passed, 0 failed**. Tests cover estimator/pipeline
construction, valid synthetic training, target/identifier exclusion,
positive-class probability selection and bounds, metrics, undefined precision,
serialization, transformed schema consistency, and prevention of holdout
access. The real validation artifacts were also reloaded and their Average
Precision values reproduced.

No final-test evaluation, class-imbalance experiment, calibration, threshold
optimization, SHAP, image/OCR integration, chatbot, or MLOps was performed.
Fraud labels and model scores are research indicators, not proof of fraud.
These 1994–1996 results do not establish performance on current or Indian
insurance claims.

## Step 5 completion checklist

- [x] Re-verify Step 4 features, target encoding, splits, ordering, and
  training-only preprocessing.
- [x] Train four requested classifiers plus a majority-prior dummy baseline
  using the same approved features and training split.
- [x] Evaluate only on validation at threshold 0.5, reporting all requested
  metrics and undefined precision transparently.
- [x] Generate actual-output validation plots and the comparison table.
- [x] Save complete preprocessing/model pipelines and per-model metadata.
- [x] Run all existing and new tests.
- [x] Keep the final test partition out of baseline training and evaluation.
- [x] Stop before Step 6 class-imbalance experiments.
