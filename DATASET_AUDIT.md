# Step 3.2 — Tabular dataset acquisition and audit

## Selected dataset and source

**Vehicle Insurance Fraud Detection (`carclaims.csv`)** is suitable as a
beginner-friendly, labeled auto-insurance benchmark because it contains
structured vehicle, accident, policy, and claimant features plus a fraud
outcome. It is not a validated production dataset and its labels are not proof
that a future claim is fraudulent.

- **Workspace archive:** `datasets/raw/insurance_claims/vehicle-insurance-fraud-detection.zip`
- **Kaggle source/mirror:** [Khushee Kapoor's Kaggle dataset](https://www.kaggle.com/datasets/khusheekapoor/vehicle-insurance-fraud-detection)
- **Related Kaggle card:** [Shivam Bansal's Vehicle Insurance Claim Fraud Detection](https://www.kaggle.com/datasets/shivamb/vehicle-claim-fraud-detection)
- **Underlying source stated on Kaggle:** Angoss Knowledge Seeker. The Kaggle cards are re-hosts; the archive itself does not independently establish insurer provenance.
- **License shown on the Khushee card:** CC0 1.0 Public Domain. Verify the card and any applicable Kaggle terms before redistribution.
- **Source-reported archive size:** 357,341 bytes. The local archive matches this size.
- **Local archive verification:** ZIP integrity check passed; member `carclaims.csv` is 3,693,324 bytes. SHA-256: `FCB1E7A11CA6E8920994B4DFBC78BF5F56D5A3C24B80ECA414888E99E37EED16`.
- **Raw preservation:** Original ZIP remains in `datasets/raw/insurance_claims/`; extraction is under `datasets/processed/insurance_claims/`.
- **Access caveat:** Kaggle metadata says the dataset is freely accessible, but the unauthenticated download request did not return a ZIP. The local archive was available for inspection; the acquisition path could not be independently authenticated. No Kaggle credentials were read or exposed.

## Measured EDA results

These are results from the local CSV, not estimates:

| Measure | Result |
|---|---:|
| Rows | 15,420 |
| Columns | 33 (32 candidate inputs + target) |
| Target column in this archive | `FraudFound` |
| Genuine / `No` | 14,497 |
| Fraud-positive / `Yes` | 923 |
| Genuine-to-fraud class ratio | 15.706:1 |
| Target missing values | 0 |
| Pandas-recognized missing cells | 0 |
| Exact duplicate rows | 0 |
| `PolicyNumber` distinct values | 15,420 |
| `RepNumber` distinct values | 16 |
| `Age == 0` rows | 320 |
| `DayOfWeekClaimed == "0"` rows | 1 |
| `MonthClaimed == "0"` rows | 1 |
| Amount-like columns found | None |
| Years | 1994, 1995, 1996 |

`FraudFound_P` appears in the related Kaggle card and secondary data dictionaries,
but **is not a column in this CSV**. This archive uses `FraudFound` (`No`/`Yes`).
The profiling tool correctly rejected the incorrect requested target, then ran
successfully with `--target FraudFound`.

The measured class imbalance means genuine claims outnumber fraud-positive
claims by about sixteen to one. This matters when later evaluating models:
accuracy alone could hide poor fraud-class detection. No model was trained and
no predictive metric was calculated.

### Actual columns

```text
Month, WeekOfMonth, DayOfWeek, Make, AccidentArea, DayOfWeekClaimed,
MonthClaimed, WeekOfMonthClaimed, Sex, MaritalStatus, Age, Fault, PolicyType,
VehicleCategory, VehiclePrice, PolicyNumber, RepNumber, Deductible,
DriverRating, Days:Policy-Accident, Days:Policy-Claim, PastNumberOfClaims,
AgeOfVehicle, AgeOfPolicyHolder, PoliceReportFiled, WitnessPresent, AgentType,
NumberOfSuppliments, AddressChange-Claim, NumberOfCars, Year, BasePolicy,
FraudFound
```

### Data quality and feature availability

- **No ordinary nulls or exact duplicates** were found by the CSV profile.
  However, `DayOfWeekClaimed` and `MonthClaimed` each contain one literal
  `"0"` value (the same row, `PolicyNumber` 1517). Pandas does not count these
  sentinel-like values as null. Review that row with the source dictionary;
  no row was edited or removed.
- **Age uses a likely unknown-value code:** 320 records have `Age == 0`, and
  all 320 have `AgeOfPolicyHolder == "16 to 17"`. A secondary data dictionary
  interprets zero age as unknown. Treat it as a review issue, not as a valid
  age or a null automatically; raw values were not changed.
- **Category consistency needs review:** comparing the category prefix in
  `PolicyType` with `VehicleCategory` flags 4,987 rows. This may reflect source
  coding semantics or inconsistency; confirm the data dictionary before
  deriving or combining these fields.
- **No claim amount field** is present, limiting amount-based investigation.
  There are also no linked claim images in this CSV.
- `PolicyNumber` has a unique value per row and equals the 1-based row index;
  rows are ordered by `Year` (1994–1996). This is a confirmed ordering/identity
  property and a serious memorization/temporal leakage risk for random splits.
- `RepNumber` has 16 values and is an insurance representative identifier
  according to the secondary data dictionary. It may encode handler-specific
  practices; review before any future feature use.
- A secondary dictionary marks `Fault`, `PoliceReportFiled`, `WitnessPresent`,
  `NumberOfSuppliments`, and `AddressChange-Claim` as later-known or timing
  unclear. These are **suspected availability/leakage risks**, not confirmed
  from an official insurer data dictionary. `AddressChange-Claim` contains
  change-time categories, not a street address; it is not an address identifier.
- The target itself is the post-investigation outcome. It is the label and
  must not be used as an input feature.

## Leakage audit

The generated name-based audit flags:

- **Identifier/memorization risks:** `PolicyNumber`, `RepNumber`.
- **Claim-process timing unclear:** `Fault`, `PoliceReportFiled`,
  `WitnessPresent`, `NumberOfSuppliments`, `AddressChange-Claim`.
- **Confirmed target-derived input columns:** none found. This does not prove
  that every other feature is safe; source lineage and decision-time
  availability still require review.
- **Confirmed structural warning:** `PolicyNumber` equals row order and rows
  are time-ordered. This is a real identifier/time signal, but not proof that
  it directly encodes the fraud label.

No features were removed, transformed, or resampled. See
[DATA_LEAKAGE_REPORT.md](./DATA_LEAKAGE_REPORT.md) for the distinction between
suspected and confirmed risks.

## Generated reports and visualizations

- [EDA JSON](./reports/eda/carclaims_profile.json): shape, headers, dtypes,
  missingness, duplicates, unique counts, class counts, imbalance, summaries,
  category profiles, correlations, and IQR outlier counts.
- [Leakage JSON](./reports/dataset_audit/carclaims_leakage.json): suspected
  fields, unique counts, duplicate count, and confirmation status.
- EDA plots under `reports/eda/`: target distribution, correlation heatmap,
  and categorical distributions.

The `reports/` output folders are Git-ignored to avoid committing detailed
dataset-derived artifacts.

## Scope and tests

Requirements were installed from `requirements.txt`; the packages were already
satisfied in the Python 3.12.10 virtual environment. The existing Pytest suite
passes: **7 passed, 0 failed**.

No SMOTE, scaling, encoding, feature removal, or model training was performed.
No CarDD, VisionPlate, or other image data was downloaded.
