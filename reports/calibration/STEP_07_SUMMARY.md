# Step 7 summary

- Calibration and selection/evaluation split seed: 42.
- Selected research calibrator: `xgboost__sigmoid`.
- Selection Brier score: 0.05421; training-prior dummy: 0.05451 (Brier skill 0.54%).
- Selection Log Loss: 0.21841; dummy: 0.22143.
- Selection Average Precision: 0.07618; dummy: 0.05777.
- The calibration improvement is modest and does not establish reliable deployment or generalization.

| subset | records | genuine_0 | fraud_positive_1 | source_row_ordinal_sha256 |
| --- | --- | --- | --- | --- |
| calibration_fit | 2078 | 1958 | 120 | e554a8b6856690436514e780d83a8e9a3575c7a996724421cf24a622e91cc16c |
| selection | 1558 | 1468 | 90 | e6c3d47b422cb5817a0823f08374b25c4bb83dc5000ffb27510e6a2b1b67c860 |
| development_evaluation | 1559 | 1468 | 91 | d02e2ad570daa7f1b09fb9ac2f27edcf063ff09e98b3249b235c83aec07cf00a |

See `CALIBRATION_REPORT.md` for all 13 configurations and diagnostic plots.
