# Preliminary data leakage audit — Step 3.2

## Scope and status

The local `carclaims.csv` was inspected without changing the source archive or
CSV. **Suspected leakage is not confirmed leakage.** The source lacks an
authoritative, claim-time data dictionary, so timing concerns still need review.
The implemented heuristic intentionally does not delete features.

## Observed carclaims findings

- The target is `FraudFound` (`No`/`Yes`) in this copy. The related Kaggle
  source card/data dictionary uses `FraudFound_P`; do not assume alternate
  mirrors have identical names or encodings.
- `PolicyNumber` is unique for all 15,420 rows, equals the 1-based row index,
  and rows are ordered by `Year` (1994–1996). This **confirms an identifier and
  time-order signal**. It is not proof the number directly encodes the label,
  but random splitting could let models memorize dataset order.
- `RepNumber` has 16 values and is described by a secondary data dictionary as
  the handling representative ID. It could encode employee/handler practices.
- `Fault`, `PoliceReportFiled`, `WitnessPresent`, `NumberOfSuppliments`, and
  `AddressChange-Claim` are flagged for uncertain claim-process timing. A
  secondary dictionary calls these later-known or unclear; that interpretation
  is not an official insurer availability guarantee.
- `FraudFound` is the outcome label and must not be a predictor. No separate
  target-derived input or confirmed post-investigation result column was
  established from this file. `confirmed_leakage` remains empty for direct
  target-derived columns; the verified row-order risk is documented above.
- Exact duplicate rows: 0. No columns were removed or transformed.

## Risks to review

| Suspected field family | Why it can leak | Review evidence needed |
|---|---|---|
| Post-investigation / SIU findings | Created after a claim was investigated; may directly encode a fraud decision | Timestamped data dictionary and claim workflow |
| Settlement, paid amount, recovery, final payment | Often known only after assessment or adjudication; may be unavailable at initial triage | Define prediction time and availability timestamp for each field |
| Fraud outcome, final decision, adjudication, target-derived flags | Direct or near-direct encoding of the target | Label-generation procedure and lineage |
| Closure, post-claim, repair invoice, future dates/events | May record events after the intended assessment point | Confirm every feature exists at the intended decision time |
| Claim/policy/customer/vehicle IDs, plate text, VIN | Can memorize repeated entities, permit cross-split contamination, or expose personal data | Identify stable entities; create entity-aware split plan later; restrict/omit from model inputs only after review |
| Exact duplicate rows or repeated entities across splits | Can inflate later validation metrics without learning generalizable patterns | Exact hashes/duplicates plus entity overlap checks after splits are defined |

An ID is not automatically label leakage. It can still create memorization,
privacy, or split-contamination risk. Vehicle damage and registration OCR
outputs are not fraud features by default and must never be treated as proof of
fraud.

## Implemented audit behavior

`src/data_exploration/leakage_audit.py` looks for conservative name patterns
covering investigation, settlement, outcome/fraud, future information,
claim-process timing and identifiers. It reports exact duplicate rows and
identifier cardinality, marks every name match as
**suspected — review required**, and records `confirmed_leakage: []` because
name matching cannot confirm temporal availability or target derivation. It
does not modify data, remove columns, select features, resample, encode, scale,
or train.

The command accepts an explicit target name:

```powershell
.\.venv\Scripts\python.exe .\src\data_exploration\leakage_audit.py `
  .\datasets\processed\insurance_claims\carclaims.csv `
  --target FraudFound
```

By default, the JSON summary is saved under `reports/dataset_audit/`. Treat
reports as local artifacts; the generated directory is ignored by Git.

## Before any future modeling step

1. Define the operational prediction timestamp (for example, initial claim
   triage) precisely.
2. Add a reviewed data dictionary with when each field is created and first
   available; record source evidence and reviewer.
3. Keep the target column separate from predictors and identify direct/derived
   target fields using lineage, not names alone.
4. Decide entity and time split rules before examining model performance.
5. Check duplicates and repeated policyholder/vehicle/claim entities across
   partitions after a split design exists.
6. Document every retained/excluded field and reason. Do not delete features
   solely because this heuristic flagged them.
