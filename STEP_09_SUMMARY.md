# Step 9 summary — SHAP explainability

- Frozen candidate: XGBoost with sigmoid calibration; research-only; threshold `0.0413937886823599` unchanged.
- SHAP modes: interventional TreeSHAP for uncalibrated raw log-odds diagnostics; PermutationExplainer for the complete calibrated positive-class probability.
- Background: 100 sampled 1994 training records; global explanations: 100 actual 1995 selection records.
- Probability reconstruction maximum residual: `1.94e-16`; validation passed.
- Top feature by mean absolute calibrated probability contribution: `BasePolicy` (`0.01006005`).
- Development-evaluation errors remain TP=82, FP=1083, TN=385, FN=9; explanations did not change model decisions.
- No final-test data was accessed; model, preprocessing, calibration, and threshold were not refit or changed.

See [EXPLAINABILITY_REPORT.md](reports/explainability/EXPLAINABILITY_REPORT.md) for detailed global/local results and limitations. Step 10 has not started.
