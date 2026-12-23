# Step 4 summary — Data preprocessing and leakage prevention

## Completed

- Re-checked the local source: 15,420 rows, 33 columns, target `FraudFound`
  (`No` 14,497; `Yes` 923); verified the source CSV still matches the member
  inside the preserved original ZIP archive.
- Created a 33-column feature-availability matrix and validated that its
  feature names exactly match the CSV header.
- Defined **initial claim assessment** as the prediction time and documented
  provisional evidence limitations, selected predictors, excluded fields,
  identifier risks, and deferred sensitivity sets.
- Configured non-destructive cleaning: validate `No`/`Yes`, map to 0/1, treat
  `Age == 0` and one literal `"0"` in each of the claim weekday/month columns
  as missing, and retain every row.
- Generated a cleaned 15,420-row copy. It contains 322 missing cells across
  320 affected rows; the source remains unchanged.
- Investigated the `PolicyType`/`VehicleCategory` mismatch: 4,987 rows have a
  `PolicyType` prefix `Sedan` and `VehicleCategory=Sport`. No categories or
  records were altered. `PolicyType` is excluded pending authoritative
  reconciliation.
- Created chronological train/validation/final-test partitions by year and
  recorded aggregate split metadata. The 1996 final test is written under a
  separate holdout directory.
- Added scikit-learn `Pipeline`/`ColumnTransformer` preprocessing for Logistic
  Regression, Random Forest, XGBoost, and LightGBM feature processing.
  Pipelines were fitted on 1994 training data only and used to transform 1995
  validation data (119 output columns each); the final test was not used for
  learned preprocessing or passed through those pipelines. Its documented
  deterministic cleaning was applied to the separate cleaned copy before
  splitting.
- Added focused preprocessing tests and updated the README with setup and
  execution commands.

## Actual split results

| Split | Year | Rows | `No` | `Yes` |
|---|---:|---:|---:|---:|
| Training | 1994 | 6,142 | 5,733 | 409 |
| Validation | 1995 | 5,195 | 4,894 | 301 |
| Final test | 1996 | 4,083 | 3,870 | 213 |

The 1994–1996 split is supported by positive examples in every partition. The
dataset still has no stable claimant or vehicle identifier, so repeated
entities cannot be audited directly. All 16 representative IDs recur across
years and remain excluded from predictors.

## Files created or updated

- `src/preprocessing/__init__.py`
- `src/preprocessing/schema_validator.py`
- `src/preprocessing/data_cleaning.py`
- `src/preprocessing/feature_audit.py`
- `src/preprocessing/data_split.py`
- `src/preprocessing/preprocessing_pipeline.py`
- `configs/preprocessing.yaml`
- `FEATURE_AVAILABILITY_MATRIX.csv`
- `PREPROCESSING_REPORT.md`
- `SPLIT_REPORT.md`
- `STEP_04_SUMMARY.md`
- `tests/test_preprocessing.py`
- Updated `requirements.txt`, `.gitignore`, and `README.md`
- Local generated artifacts (Git-ignored): cleaned CSV, split CSVs,
  `cleaning_manifest.json`, `feature_audit.json`, and `split_manifest.json`

## Validation

- Python: 3.12.10.
- `scikit-learn` added to `requirements.txt` and installed in `.venv`
  (1.10.0).
- `python -m pytest -q`: **18 passed, 0 failed**.
- Feature matrix coverage: 33 of 33 source columns.
- Source preservation: extracted CSV bytes match the original ZIP member.
- All four preprocessing pipelines fit on training data and transformed
  validation data into the same 119-column schema.

## Explicitly not done

No model was trained. No resampling, feature selection, probability
calibration, threshold selection, SHAP, image/OCR processing, chatbot, or
MLOps work was performed. No learned preprocessing was fit on the final test,
and no final-test model evaluation was performed.

## Remaining issues and next step

The source data dictionary and label-generation process need authoritative
confirmation. Review protected/proxy features, investigate historical
distribution shift, and determine whether any stable entity identifiers can
be obtained lawfully before modeling. After approval, the next milestone may
begin model development using only training/validation data for development
and keeping 1996 sealed for final evaluation.

## Step 4 completion checklist

- [x] Verify source schema, target, and known data-quality observations.
- [x] Document every feature's provisional availability and action.
- [x] Preserve source data; log configurable cleaning and target encoding.
- [x] Keep `PolicyNumber`, `RepNumber`, uncertain/post-assessment fields, and
  target out of conservative predictors; keep `Year` split-only.
- [x] Create reproducible chronological split configuration and aggregate
  metadata.
- [x] Keep final test rows in a separate holdout folder and out of pipeline
  fitting/transformation.
- [x] Add model-family-appropriate preprocessing pipelines and tests.
- [x] Run all existing and new tests.
- [x] Stop before model training and await approval.
