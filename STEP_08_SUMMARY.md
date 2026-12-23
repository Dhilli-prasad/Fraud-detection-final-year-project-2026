# Step 8 summary

- Provisional research model: `xgboost__sigmoid` (sigmoid).
- Frozen threshold: 0.041394, selected by F2.
- Selection precision/recall/workload: 6.81% / 90.00% / 76.38%.
- The 20% precision target was infeasible; the approximate 10% review budget point had low recall. No reliable deployment candidate is established.

| strategy | feasible | threshold | precision | precision_defined | recall | f1 | f2 | specificity | balanced_accuracy | false_positive_rate | false_negative_rate | true_positives | true_negatives | claims_flagged_percent | budget_gap_percentage_points | false_positives | false_negatives | false_positives_per_1000 | reason |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A_default_0_5 | True | 0.50000 | 0.00000 | False | 0.00000 | 0.00000 | 0.00000 | 1.00000 | 0.50000 | 0.00000 | 1.00000 | 0.00000 | 1468.00000 | 0.00000 | N/A | 0.00000 | 90.00000 | 0.00000 |  |
| B_maximize_f1 | True | 0.07368 | 0.08621 | True | 0.33333 | 0.13699 | 0.21186 | 0.78338 | 0.55836 | 0.21662 | 0.66667 | 30.00000 | 1150.00000 | 22.33633 | N/A | 318.00000 | 60.00000 | 204.10783 |  |
| C_maximize_f2 | True | 0.04139 | 0.06807 | True | 0.90000 | 0.12656 | 0.26129 | 0.24455 | 0.57228 | 0.75545 | 0.10000 | 81.00000 | 359.00000 | 76.37997 | N/A | 1109.00000 | 9.00000 | 711.81001 |  |
| D_maximize_balanced_accuracy | True | 0.05068 | 0.07368 | True | 0.70000 | 0.13333 | 0.25926 | 0.46049 | 0.58025 | 0.53951 | 0.30000 | 63.00000 | 676.00000 | 54.87805 | N/A | 792.00000 | 27.00000 | 508.34403 |  |
| E_recall_at_least_70_percent | True | 0.05068 | 0.07368 | True | 0.70000 | 0.13333 | 0.25926 | 0.46049 | 0.58025 | 0.53951 | 0.30000 | 63.00000 | 676.00000 | 54.87805 | N/A | 792.00000 | 27.00000 | 508.34403 |  |
| F_precision_at_least_20_percent | False | N/A | N/A | False | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | No selection threshold achieved precision >= 20%. |
| G_nearest_10_percent_investigation_budget | True | 0.08301 | 0.07051 | True | 0.12222 | 0.08943 | 0.10659 | 0.90123 | 0.51172 | 0.09877 | 0.87778 | 11.00000 | 1323.00000 | 10.01284 | 0.01284 | 145.00000 | 79.00000 | 93.06804 |  |

See `THRESHOLD_SELECTION_REPORT.md` for costs, confusion matrices, and limitations.

Reproduce with `python -m src.models.train_calibrators` followed by `python -m pytest -q` from the project root.
