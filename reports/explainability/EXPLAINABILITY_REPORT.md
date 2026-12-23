# Step 9 — Explainability report

## Frozen model and scope

- Selected artifact: unweighted XGBoost with frozen sigmoid (Platt) calibration.
- Model version: `step_07_08_provisional`; status: `research_only`.
- Full-precision frozen review threshold: `0.0413937886823599`.
- Threshold and artifact hashes were unchanged by this workflow.
- Risk categories remain disabled; the response carries a continuous probability and a binary review recommendation only.
- Only the 1994 training split and 1995 development/validation subsets were read. The 1996 final-test split was not opened.
- The Step 7/8 development evaluation had TP=82, FP=1083, TN=385, FN=9; precision=7.04%, recall=90.11%, and 74.73% of claims flagged.

The threshold is a research-only review rule, not a finding of fraud. At the frozen setting the model has low precision and many false positives. A person must not treat a score or explanation as proof or use it to automatically reject a claim.

## SHAP modes

### Base-model diagnostics

TreeSHAP explains the XGBoost classifier output with `model_output='raw'`. For the saved `binary:logistic` objective this is the uncalibrated raw margin/log-odds, **not** a probability and **not** the sigmoid-calibrated probability. Encoded one-hot contributions were summed back to original feature fields before ranking. On the global explanation sample, the maximum additivity residual was `5.1e-06` (tolerance `1e-05`).

### Complete calibrated probability

The preferred future user-facing mode is SHAP PermutationExplainer over the original named 23 claim fields. Its schema-preserving masker substitutes actual 1994 background values, preserving categorical levels and numeric values; the callable returns the frozen model's positive-class sigmoid-calibrated probability. No individual TreeSHAP value was passed through sigmoid.

- Training background: 100 sampled from 6,142 1994 training records; class counts `{'0': 93, '1': 7}` (full training counts `{'0': 5733, '1': 409}`).
- Global sample: 100 real claims from the saved 1995 selection subset; class counts `{'0': 94, '1': 6}`.
- Error analysis: up to 25 cases per outcome group, from the frozen 1995 development-evaluation subset.
- Global probability reconstruction maximum residual: `1.94e-16` (tolerance `1e-06`).
- Prediction wrapper maximum difference from the existing prediction service: `0`.
- Background sensitivity: alternate 100-record training-only background; Spearman rank correlation `1.0000`, top-10 overlap 9/10, base-value absolute difference `0.00510303`.
- Reproducibility check maximum contribution difference: `0`.
- Runtime: total `95.48s`; calibrated global SHAP `37.09s`; sampled error analysis `33.04s`.

## Global ranking — top ten calibrated probability contributors

Importance is mean absolute probability-space contribution across the 100 sampled selection records. Signed means indicate average direction in that sample; they are descriptive and not causal.

| Rank | Original feature | Mean absolute contribution | Mean signed contribution |
|---:|---|---:|---:|
| 1 | BasePolicy | 0.01006005 | 0.00030434 |
| 2 | Month | 0.00538983 | -0.00079720 |
| 3 | MonthClaimed | 0.00367936 | -0.00129904 |
| 4 | Age | 0.00241483 | -0.00022762 |
| 5 | VehiclePrice | 0.00199780 | -0.00045493 |
| 6 | AgeOfVehicle | 0.00187037 | 0.00058329 |
| 7 | Make | 0.00173438 | -0.00004738 |
| 8 | DayOfWeek | 0.00141189 | -0.00010411 |
| 9 | DayOfWeekClaimed | 0.00130565 | 0.00012175 |
| 10 | AccidentArea | 0.00128387 | -0.00021738 |

See `global_feature_importance.csv` for all 23 original features and separately labelled raw-margin diagnostics. The one-hot feature contributions were summed with their signs before absolute values and ranking.

## Local examples

`local_explanations.json` and the local contribution CSVs include actual historical labels, frozen probability, full threshold, review outcome, base value, top positive/negative contributions, units and exact reconstruction residual for true-positive, false-positive, true-negative, false-negative, and near-threshold examples. The five user-facing examples were chosen only from complete records because the reusable explanation service returns insufficient-information when required fields are missing; 27 incomplete development-evaluation records (all with a missing Age value) were excluded from local case selection. Their source row ordinals refer only to the 1995 development file. Global and group analysis still use the frozen pipeline's training-fitted missing-value handling and do not invent values.

| Case | 1995 row | Historical label | Calibrated probability | Review recommendation | Largest positive contributors | Largest negative contributors | Residual |
|---|---:|---:|---:|---|---|---|---:|
| true_positive | 2928 | 1 | 0.063776 | manual_review_recommended | BasePolicy, Month, AgeOfPolicyHolder | VehiclePrice, Age, MaritalStatus | -9.71e-17 |
| false_positive | 2596 | 0 | 0.064895 | manual_review_recommended | BasePolicy, Make, MonthClaimed | Age, AgeOfVehicle, AgeOfPolicyHolder | -1.39e-16 |
| true_negative | 2228 | 0 | 0.035507 | standard_assessment | Month, VehiclePrice, Deductible | BasePolicy, Age, Make | 6.94e-17 |
| false_negative | 158 | 1 | 0.035867 | standard_assessment | NumberOfCars, DayOfWeek, Age | BasePolicy, Month, VehicleCategory | 3.47e-17 |
| near_threshold | 424 | 0 | 0.041423 | manual_review_recommended | Month, Age, AgeOfVehicle | BasePolicy, VehiclePrice, VehicleCategory | -7.63e-17 |

Contribution wording means “increased/decreased the model output relative to the reference prediction.” It does not mean a feature caused fraud or proves wrongdoing.

## False-positive behaviour

The frozen threshold produced 1083 false positives in the complete development-evaluation subset. The explanation comparison used the documented sample counts `{'true_positive': 25, 'false_positive': 25, 'true_negative': 25, 'false_negative': 9}`. Top-ten feature overlap between sampled true-positive and false-positive patterns was 8 features: Age, AgeOfVehicle, BasePolicy, Make, Month, MonthClaimed, VehiclePrice, WeekOfMonth. Review `error_analysis.csv` for means and bootstrap intervals.

Similar contributions in both groups would show that the model responds to similar patterns among both labels in this sample. SHAP does not establish why errors occurred. Limited discrimination, the narrow feature set, historical label uncertainty, temporal/data-shift effects, and prior validation reuse are plausible limitations to investigate, not conclusions established by these explanations.

## Demographic and proxy-sensitive fields

The table below reports actual sampled probability-space contributions for sensitive or proxy-prone fields. The sample is 100 claims from the selection subset; counts are within that sample.

| Feature | Value/scope | n | Mean signed contribution | Mean absolute contribution |
|---|---|---:|---:|---:|
| Age | all_observed_sample | 100 | -0.000228 | 0.002415 |
| AgeOfPolicyHolder | 16 to 17 | 1 | 0.002735 | 0.002735 |
| AgeOfPolicyHolder | 21 to 25 | 1 | 0.007104 | 0.007104 |
| AgeOfPolicyHolder | 26 to 30 | 1 | -0.002458 | 0.002458 |
| AgeOfPolicyHolder | 31 to 35 | 40 | -0.000115 | 0.000215 |
| AgeOfPolicyHolder | 36 to 40 | 24 | -0.000634 | 0.000796 |
| AgeOfPolicyHolder | 41 to 50 | 18 | 0.001189 | 0.001189 |
| AgeOfPolicyHolder | 51 to 65 | 12 | -0.001947 | 0.001947 |
| AgeOfPolicyHolder | over 65 | 3 | 0.000325 | 0.000325 |
| Sex | Female | 16 | -0.003289 | 0.003289 |
| Sex | Male | 84 | 0.000382 | 0.000386 |
| MaritalStatus | Divorced | 1 | -0.003055 | 0.003055 |
| MaritalStatus | Married | 69 | 0.000712 | 0.000712 |
| MaritalStatus | Single | 30 | -0.001621 | 0.001621 |
| AccidentArea | Rural | 9 | 0.005925 | 0.005925 |
| AccidentArea | Urban | 91 | -0.000825 | 0.000825 |

These fields can encode sensitive or proxy information. The analysis is descriptive and is not a fairness assessment; SHAP cannot establish fairness or justify a feature's use. No features were removed and no model was retrained.

## Plots

- `global_shap_beeswarm.png`
- `mean_absolute_shap_importance.png`
- `dependence_basepolicy.png`
- `dependence_month.png`
- `dependence_monthclaimed.png`
- `dependence_age.png`
- `dependence_vehicleprice.png`
- `dependence_ageofvehicle.png`
- `dependence_make.png`
- `dependence_dayofweek.png`
- `feature_contribution_distributions.png`
- `training_background_class_distribution.png`
- `local_true_positive_waterfall.png`
- `local_false_positive_waterfall.png`
- `local_true_negative_waterfall.png`
- `local_false_negative_waterfall.png`
- `local_near_threshold_waterfall.png`
- `local_true_positive_force.png`
- `local_false_positive_force.png`
- `local_true_negative_force.png`
- `local_false_negative_force.png`
- `local_near_threshold_force.png`

## Limitations

- The 1995 validation data and its subsets were previously used during model selection; they are not independent.
- The error-analysis groups are sampled and have uncertainty intervals; bootstrap intervals do not account for model-selection or distribution shift.
- Independent masking can combine individually real feature values into implausible cross-feature records.
- Permutation explanations depend on the sampled background, feature dependence, and permutation budget; rankings may be unstable.
- TreeSHAP is diagnostic-only in raw-margin units. The calibrated probability explanation is model-agnostic and more computationally expensive.
- Historical labels and feature availability are uncertain; no result establishes performance in current Indian motor insurance.
- An explanation is a description of a frozen model, not an explanation of the true causal process.

## Reproducible PowerShell commands

```powershell
python -m pip install -r .\requirements.txt
.\.venv\Scripts\python.exe -m src.explainability.run_explainability --config .\configs\explainability.yaml --overwrite
.\.venv\Scripts\python.exe -m pytest -q
```
