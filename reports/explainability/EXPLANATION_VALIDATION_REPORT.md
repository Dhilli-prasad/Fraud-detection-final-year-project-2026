# Explanation validation

| Check | Result |
|---|---|
| Selected XGBoost/sigmoid metadata and frozen threshold | Verified; `0.0413937886823599` |
| 1994 training split fingerprint | Verified; only train.csv loaded |
| 1995 validation fingerprint and exact subset assignments | Verified |
| 1996 final-test access | No; no holdout path was loaded |
| Excluded target, identifiers and Year | Absent from all 23 model inputs |
| Original base estimator vs frozen calibrated estimator | Maximum probability difference `0` |
| Positive-class probability wrapper vs prediction service | Maximum difference `0` |
| TreeSHAP output shape | `[100, 119]` |
| TreeSHAP raw-margin additivity | Maximum residual `5.1e-06`; tolerance `1e-05` |
| Calibrated SHAP output shape | `[100, 23]` |
| Calibrated-probability reconstruction | Maximum residual `1.94e-16`; tolerance `1e-06` |
| Background sensitivity | Spearman `1.0000`; top-10 overlap `9/10` |
| Reproducibility | Maximum difference `0` |
| Risk tiers | Disabled |
| Model, preprocessing, calibration, threshold fit/changes | None |

Any failed additivity or wrapper-equivalence check stops report generation. The full values, tolerances, sample sizes, random seeds, package versions, class distributions, and runtimes are in `explanation_validation.json`.
