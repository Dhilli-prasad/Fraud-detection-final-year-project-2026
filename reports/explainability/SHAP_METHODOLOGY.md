# SHAP methodology

## Frozen model

The analysis loads `artifacts/selected_model/provisional_calibrated_model.joblib`; it does not call `fit`, retrain XGBoost, refit preprocessing, refit sigmoid calibration, or select a threshold. It verifies the 1994/1995 data fingerprints and uses the exact full-precision cutoff `0.0413937886823599`.

## TreeSHAP diagnostics

The saved pipeline's fitted preprocessing transforms the approved 23 original features to 119 columns. It returns a sparse one-hot matrix. In this fitted XGBoost pipeline, implicit sparse zeros follow XGBoost's missing-value path; therefore the dense matrix supplied to TreeSHAP replaces those implicit zeros with `NaN`. This conversion was checked against the original sparse prediction output. Interventional `shap.TreeExplainer` receives a stratified 100-row background drawn only from the original 1994 training split, and explains XGBoost's raw margin. For binary logistic XGBoost the raw margin is a log-odds quantity `m`; the uncalibrated probability would be `1 / (1 + exp(-m))`. TreeSHAP terms add to `m`. The later saved sigmoid calibration is a separate fitted mapping; applying sigmoid to individual terms would be mathematically invalid and was not done.

Encoded feature values belonging to an original categorical field were summed with sign intact. Mean absolute importance was calculated only after this grouping. This gives one source-field ranking rather than overstating a feature because it has many one-hot levels.

## Calibrated-probability Permutation SHAP

For an original feature vector `x`, the explained function is

`f(x) = P(FraudFound = 1 | x)` returned by the saved complete calibrated pipeline.

With background records `b` from 1994, each masked evaluation replaces hidden feature positions with the corresponding values from those real background rows. The custom masker uses equality for categorical values, rather than a numeric distance, and the predictor restores numeric dtypes before calling the frozen pipeline. No one-hot representation is exposed to the user-facing explanation.

For each claim, SHAP gives a reference value `phi_0` and feature contributions `phi_j` with

`phi_0 + sum(phi_j) ~= f(x)`.

The recorded maximum residual on the primary sample is `1.94e-16`; the acceptance tolerance is `1e-06`. Contributions are absolute probability units on a 0-to-1 scale, not percentages unless multiplied by 100. A contribution of `0.01` corresponds to one percentage point of the estimated model probability relative to the SHAP reference.

## Sampling and limitations

The 100-row primary background was stratified by the original 1994 labels and sampled without replacement with seed 42, preserving the natural class ratio as closely as integer sample counts allow; actual counts are recorded in `explanation_validation.json`. The 100 global explanation records are likewise stratified from the 1995 selection subset. The separate error comparison samples up to 25 records from each frozen development-evaluation confusion group. A second 100-row 1994 background and 25 shared global records measure background sensitivity.

Independent masking preserves each original value/category but may create combinations that did not occur in the data. Correlated features can make attribution allocation non-unique. One or two sampled permutation paths are computationally practical, but are approximate and may be unstable. Results are not causal explanations, fraud evidence, fairness certification, or proof of generalization.
