# Step 4 — Feature availability and preprocessing report

## Scope and evidence

This report covers the local `carclaims.csv` source only. The prediction time is
defined as **initial claim assessment**, before later investigation or
settlement outcomes. The source does not include an authoritative insurer
data dictionary or timestamped feature lineage. Column meanings and timing
judgments are therefore provisional where they rely on the secondary
[data dictionary linked from the dataset guide](./DATASET_GUIDE.md).

The complete 33-column review is in
[FEATURE_AVAILABILITY_MATRIX.csv](./FEATURE_AVAILABILITY_MATRIX.csv). The
matrix was checked against the actual CSV header: all 33 source fields appear
exactly once.

## Actual source and cleaning results

Source: `datasets/processed/insurance_claims/carclaims.csv`  
Preserved source archive:
`datasets/raw/insurance_claims/vehicle-insurance-fraud-detection.zip`

The source has **15,420 rows and 33 columns**. Its target is `FraudFound`:
14,497 `No` and 923 `Yes`. No ordinary null cells or exact duplicate source
rows were found. The cleaned copy has the same 15,420 rows and 33 columns; no
rows were removed. The source CSV still matches the `carclaims.csv` member
inside the preserved ZIP archive.

| Cleaning action | Observed count | Decision |
|---|---:|---|
| `Age == 0` | 320 rows | Treat zero as an unknown-value code and replace with missing; do not delete rows. The secondary dictionary supports this interpretation, but it is not an authoritative insurer definition. |
| `DayOfWeekClaimed == "0"` | 1 row | Replace the sentinel with missing; retain the row. |
| `MonthClaimed == "0"` | 1 row | Replace the sentinel with missing; retain the row. |
| Rows affected by any configured missing code | 320 rows | One row contains all three sentinels. |
| Missing cells after cleaning | 322 cells | The source had 0 Pandas-recognized missing cells; these 322 are intentionally introduced from the three configured sentinel codes. |
| Target values | 15,420 rows | Validate `No`/`Yes`, encode `No = 0`, `Yes = 1`, and keep `FraudFound` as `y`, never as a predictor. |
| Rows removed | 0 | Cleaning is copy-based and row-preserving. |

The cleaning manifest is written to
`reports/preprocessing/cleaning_manifest.json`; the cleaned CSV is written to
`datasets/processed/insurance_claims/carclaims_cleaned.csv`. Both are generated
local artifacts and are excluded from Git. No field was overwritten in the
source file.

The age sentinel needs caution: all 320 `Age == 0` rows also have
`AgeOfPolicyHolder == "16 to 17"`. This co-occurrence is a reason to document
the decision, not a basis for inferring or fabricating an exact age.

### Policy type/category investigation

Comparing the first part of `PolicyType` (before `" - "`) with
`VehicleCategory` gives this observed cross-tab:

| `PolicyType` prefix | VehicleCategory Sedan | Sport | Utility |
|---|---:|---:|---:|
| Sedan | 9,671 | 4,987 | 0 |
| Sport | 0 | 371 | 0 |
| Utility | 0 | 0 | 391 |

The 4,987 mismatches all have the `PolicyType` prefix `Sedan` and
`VehicleCategory=Sport`. This is a confirmed pattern in the CSV, but its cause
is not established. No records or categories were changed or removed.
`PolicyType` is excluded from the conservative feature set until an
authoritative definition or reconciliation is available; `VehicleCategory`
remains unchanged and is retained provisionally.

## Feature availability decisions

### Conservative primary predictors — 23 fields

```text
Month, WeekOfMonth, DayOfWeek, Make, AccidentArea, DayOfWeekClaimed,
MonthClaimed, WeekOfMonthClaimed, Sex, MaritalStatus, Age, VehicleCategory,
VehiclePrice, Deductible, DriverRating, Days:Policy-Accident,
Days:Policy-Claim, PastNumberOfClaims, AgeOfVehicle, AgeOfPolicyHolder,
AgentType, NumberOfCars, BasePolicy
```

These are provisionally treated as available from accident intake, the
policyholder/vehicle record, or claim filing. This is a research baseline, not
a verified production-time guarantee. `Age` and the two claim-date fields use
the documented sentinel handling above. `Sex`, `MaritalStatus`, `Age`, and
other policy/agent attributes may be sensitive or proxy variables and require
fairness and governance review before any real-world use.

### Excluded, target, or split-only fields — 10 fields

| Field(s) | Decision |
|---|---|
| `FraudFound` | Target only; encode to `y` and never provide to a transformer as an input. |
| `PolicyNumber` | Identifier; unique per row and exactly equal to row order 1–15,420. It is also aligned to year blocks, so it can enable memorization and act as a time proxy. Exclude from predictors; retain only for audit provenance. |
| `RepNumber` | Identifier with 16 values. It appears in all three year partitions and could encode handler-specific practice or operational bias. Exclude from the primary predictors. |
| `Year` | Use only to form chronological partitions and report temporal coverage; do not include in primary predictors. |
| `Fault` | Availability and assignment time are uncertain; exclude until timestamped workflow evidence is available. |
| `PolicyType` | Meaning is unresolved because of the 4,987-row mismatch; exclude until reconciled. |
| `PoliceReportFiled`, `WitnessPresent`, `NumberOfSuppliments` | Conservatively treated as post-assessment based on the secondary dictionary; exclude from the initial-assessment feature set. |
| `AddressChange-Claim` | Exact meaning and temporal reference are uncertain; exclude pending evidence. It is not a street-address field. |

No columns are deleted from the cleaned table. The configuration separates
the predictor allowlist from the excluded fields.

### Future sensitivity sets, not used in this milestone

`configs/preprocessing.yaml` records four deferred experiments:

1. Add `PolicyType` only after resolving its semantic mismatch.
2. Examine claim-process fields only if timestamps prove that they existed at
   the chosen prediction time (otherwise use them only in a clearly later
   decision-time study).
3. Use `RepNumber` only for an operational-bias sensitivity analysis with a
   representative-grouped evaluation design.
4. Add `Year` only as a temporal-drift diagnostic, not as the primary model
   feature.

None of these sensitivity sets is enabled or analyzed here.

## Preprocessing pipelines

The reusable implementation is in
[`src/preprocessing/preprocessing_pipeline.py`](./src/preprocessing/preprocessing_pipeline.py).
It uses scikit-learn `Pipeline` and `ColumnTransformer`:

- The five numeric predictors use median imputation. Logistic Regression also
  uses `StandardScaler`; scaling is omitted for Random Forest, XGBoost, and
  LightGBM because tree splits do not depend on feature units in the same way
  as linear optimization.
- The 18 categorical predictors use a constant missing-value token followed
  by `OneHotEncoder(handle_unknown="ignore")`. A category appearing later in
  validation data therefore does not break transformation.
- Range-valued source fields remain categorical; no ordinal encoding is used
  because authoritative category-order definitions are unavailable.
- All 23 predictors are explicitly listed; `remainder="drop"` prevents
  accidental inclusion of target, identifier, or excluded columns.
- XGBoost and LightGBM libraries are not required or installed for these
  preprocessing-only pipelines. No classifier, model, or performance result
  was created.

The implementation was exercised on actual data by fitting each preprocessing
pipeline on the 1994 training features only, then transforming 1995 validation
features. Each produced 119 transformed columns. The final-test features were
not passed through a learned preprocessing pipeline. Deterministic sentinel
handling and target encoding were applied to the separate cleaned copy before
the year split, using fixed configuration rather than statistics learned from
the data. During later cross-validation, keep the full preprocessing pipeline
inside each fold so that imputers, category vocabularies, and scalers are
learned independently from that fold's training rows.

No SMOTE, undersampling, feature selection, calibration, threshold selection,
SHAP, or model training has been performed.

## Remaining limitations

- The source feature dictionary and label-generation process are not
  authoritative or timestamped; all feature timing is provisional.
- The benchmark covers 1994–1996 and may not transfer to current insurance
  workflows or Indian claims.
- No claim amount, linked vehicle images, claimant identifier, or vehicle
  identifier is available in this file. Repeated-entity overlap cannot be
  audited beyond the available row and representative identifiers.
- This tabular dataset does not support claims about image damage, OCR, or a
  multimodal fraud assessment.
- The dataset's fraud labels are benchmark labels, not proof that any new
  claim is fraudulent.

## Reproducible commands

Run from the project root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m src.preprocessing.data_cleaning `
  --config .\configs\preprocessing.yaml
.\.venv\Scripts\python.exe -m src.preprocessing.feature_audit `
  --config .\configs\preprocessing.yaml
.\.venv\Scripts\python.exe -m src.preprocessing.data_split `
  --config .\configs\preprocessing.yaml
.\.venv\Scripts\python.exe -m pytest
```
