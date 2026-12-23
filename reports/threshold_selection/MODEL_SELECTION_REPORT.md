# Provisional model selection report

- Candidate: `xgboost__sigmoid`
- Calibration: `sigmoid`
- Threshold: `0.041394`
- Selection rule: Lowest selection-subset Brier score among calibrated configurations with Average Precision at least the training-prior dummy, positive Brier skill, and Log Loss below the dummy; if none qualify, the lowest Brier configuration is retained only as a research candidate.
- Research status: `no_reliable_deployment_candidate`

- Selection AP: 0.07618; selection Brier: 0.05421; selection Log Loss: 0.21841.
- Development-evaluation AP: 0.09302; precision/recall at frozen threshold: 7.04% / 90.11%; workload: 74.73%.

This research candidate is not production-ready. The precision target was infeasible and the recall-oriented threshold flags most claims for review. See the detailed calibration and threshold reports.
