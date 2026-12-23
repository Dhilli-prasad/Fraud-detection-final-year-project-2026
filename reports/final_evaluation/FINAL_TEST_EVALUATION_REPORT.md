# 1996 final-test evaluation — one-shot frozen protocol

- Rows: 4083; positive labels: 213; positive prevalence: 5.2168%.
- Frozen model: XGBoost + sigmoid; probability threshold: `0.0413937886823599`.
- Dataset SHA-256: `38ae59c4ef320a7bca97e8c71d3177a82e9b3e9389fe63f59398620d8dfba5b0`.
- No model, preprocessing, calibration, or threshold changes were made after evaluation.

## Probability quality and ranking

- Average precision: 0.106457.
- ROC AUC: 0.659732.
- Brier score: 0.048703.
- Brier skill versus fixed 1994 training-prior dummy (`409/6142`): 0.019157.
- Log loss: 0.198094.
- 10-bin ECE: 0.009334.
- Calibration intercept/slope: {'intercept': 1.6316538988396034, 'slope': 1.6554997987465985}.
- Mean predicted probability: 5.8649%; observed holdout prevalence: 5.2168%.

## Frozen-threshold operating metrics

- Precision: 0.061613; recall: 0.896714; F1: 0.115303; F2: 0.241650.
- Specificity: 0.248320; FPR: 0.751680; FNR: 0.103286.
- Flagged workload: 3100 (75.9246%).
- Confusion matrix `[genuine, fraud]` rows/columns: `[[961, 2909], [22, 191]]`.

At the conventional 0.5 threshold, the frozen model flagged 0/4,083 claims; precision is undefined, recall is 0, and all 213 positive labels were missed. The fixed review threshold above was not adjusted after holdout evaluation.

The machine-readable JSON preserves a legacy helper's fixed `*_at_0_5` field names inside `probability_metrics`; because that helper received the frozen threshold, those values correspond to 0.0413937886823599. Use the separate `threshold_0_5_metrics` object for the actual 0.5 operating point. The two operating points are reported separately here.

## Bootstrap uncertainty

2,000 accepted row-bootstrap samples; seed 42. Intervals: `{"average_precision": [0.08279072293011273, 0.14186266777539858], "brier_score": [0.042910742937216695, 0.05439793460363914], "flagged_workload_at_frozen_threshold": [0.7460200832721039, 0.772226304188097], "log_loss": [0.18026485760395258, 0.21585733255083], "precision_at_frozen_threshold": [0.05340949068170025, 0.07004076488373992], "recall_at_frozen_threshold": [0.8549128591615639, 0.9365098722415796], "roc_auc": [0.6223100077161534, 0.6947401741773788]}`.

## Fixed figures

![ROC curve](final_test_roc.png)
![Precision-recall curve](final_test_precision_recall.png)
![Reliability diagram](final_test_reliability.png)

## Limitations

This is a single retrospective evaluation on a historical holdout. It does not establish modern-market performance, production readiness, or fraud. The threshold only defines a research review recommendation. Claims require human review; automatic rejection is prohibited.
