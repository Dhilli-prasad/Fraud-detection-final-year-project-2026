# Step 4 — Chronological split report

## Decision

The source contains three consecutive years, and each year has a substantial
number of fraud-positive rows. The configured split is therefore:

- **1994 — training**
- **1995 — validation**
- **1996 — final test**

This follows time rather than randomly shuffling rows, which is important
because `PolicyNumber` equals the 1-based row position and the rows are
already ordered by year. The year partition is reproducible and has no
randomness.

## Actual class distributions

| Partition | Year | Rows | Genuine (`No`) | Fraud-positive (`Yes`) | Fraud-positive share |
|---|---:|---:|---:|---:|---:|
| Training | 1994 | 6,142 | 5,733 | 409 | 6.66% |
| Validation | 1995 | 5,195 | 4,894 | 301 | 5.79% |
| Final test | 1996 | 4,083 | 3,870 | 213 | 5.22% |
| **Total** | 1994–1996 | **15,420** | **14,497** | **923** | **5.99%** |

Each partition has positive examples, so the proposed split is usable for
future development and one later holdout evaluation. This does not establish
statistical power for every subgroup or representativeness beyond this
historical dataset. The overall genuine-to-fraud ratio is approximately
15.71:1.

## Overlap and integrity checks

- The source has **0 exact duplicate rows**.
- Each source row receives exactly one split label; the generated manifest
  reports `row_overlap: false`.
- `PolicyNumber` is unique across all 15,420 rows, with **0 identifier overlap**
  between partitions. Its 1994, 1995, and 1996 ranges are 1–6,142,
  6,143–11,337, and 11,338–15,420 respectively.
- All 16 `RepNumber` values occur in each year. These are representative IDs,
  not customer or vehicle IDs; their cross-year presence is an operational
  grouping/bias concern, not proof that claims are duplicates.
- The source contains no stable claimant or vehicle identifier. Therefore,
  repeated customers/vehicles across years cannot be ruled out from this file.

## Holdout handling

The split writer places the development partitions at:

```text
datasets/processed/insurance_claims/splits/development/train.csv
datasets/processed/insurance_claims/splits/development/validation.csv
```

The final test CSV is separated at:

```text
datasets/processed/insurance_claims/splits/holdout/final_test.csv
```

The test file is Git-ignored. No model development code consumes it. The split
manifest contains only aggregate counts, years, and audit summaries; it does
not list row identifiers. The final test features were not used to fit or
passed through a learned preprocessing pipeline in this milestone. Fixed,
documented sentinel handling and target encoding were applied to the separate
cleaned copy before partitioning; no statistics were learned from any
partition for those operations. Do not use the final test rows for feature
selection, tuning, calibration, or threshold setting.

`Year` is used only to assign and describe partitions. It is not in the
primary predictor set. `PolicyNumber` is retained in the data files for
provenance checks but excluded from all transformer inputs.

## Configuration and reproducibility

The year-to-partition mapping and source/target paths are in
`configs/preprocessing.yaml`. Re-run the split using:

```powershell
.\.venv\Scripts\python.exe -m src.preprocessing.data_split `
  --config .\configs\preprocessing.yaml
```

Aggregate output is written to
`reports/preprocessing/split_manifest.json`. No resampling, model fitting,
calibration, final-test feature inspection, or model evaluation was performed.
