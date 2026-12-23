# Step 3.2 summary — Tabular dataset acquisition and exploration

## Completed

- Reviewed the existing dataset guide, source audit, and previous milestone
  summary.
- Selected the Kaggle-hosted Angoss/`carclaims` vehicle insurance fraud dataset.
  The local archive was available under `datasets/raw/insurance_claims/`;
  ZIP integrity passed and the archive was preserved.
- Extracted `carclaims.csv` to `datasets/processed/insurance_claims/`.
- Generated actual EDA JSON, plots, and a leakage audit using the observed
  target `FraudFound`.
- Recorded source, measured data quality, feature availability, and leakage
  findings in [DATASET_AUDIT.md](./DATASET_AUDIT.md),
  [DATASET_GUIDE.md](./DATASET_GUIDE.md), and
  [DATA_LEAKAGE_REPORT.md](./DATA_LEAKAGE_REPORT.md).
- Ran `pip install -r requirements.txt`; all declared dependencies were
  already satisfied. Kaggle credentials were not read or exposed.
- No CarDD, VisionPlate, or other image data was downloaded.

## Actual dataset findings

- 15,420 rows, 33 columns; target `FraudFound`.
- `No`: 14,497; `Yes`: 923; class ratio approximately 15.71:1.
- 0 Pandas-recognized nulls and 0 exact duplicate rows.
- `PolicyNumber` is unique and equals row order; rows are time-ordered by year.
- `Age == 0`: 320 rows; one row has `"0"` in each claimed weekday/month field.
- No claim amount column was found.

## Validation status

Existing Pytest suite: **7 passed, 0 failed**. EDA and leakage tools completed
successfully. Reports are saved in the Git-ignored `reports/eda/` and
`reports/dataset_audit/` folders.

## Unresolved issues

1. The source's target and feature names vary by mirror (`FraudFound` vs
   `FraudFound_P`); provenance/label definitions need authoritative
   confirmation.
2. The age and date `"0"` values and 4,987 `PolicyType`/`VehicleCategory`
   prefix mismatches need data dictionary review.
3. Confirm claim-time availability for flagged fields before any modeling.
4. Evaluate a time-aware split design; do not randomly split on row order.
5. The public dataset is historical (1994–1996) and may not generalize to
   current Indian claim workflows.

## Step 4 recommendation — wait for approval

Before proceeding to modeling, review the data quality/leakage findings and
define a research question, a prediction timestamp, and a time-aware evaluation
split. No feature selection, preprocessing, resampling, or training has been
performed.
