# InsureAI calibration and review threshold

This original project-authored methodology record is not official insurance guidance or an insurer policy.

## Frozen configuration

The saved research candidate uses XGBoost with sigmoid calibration. Its frozen review threshold is 0.0413937886823599. Risk tiers are disabled. No chatbot response can change this threshold or the model artifact.

## Interpretation

The threshold is a research review setting, not an automatic rejection rule and not proof that a claim is fraudulent. The saved development evaluation reports precision 7.04%, recall 90.11%, false-positive rate 73.77%, and 74.73% flagged workload. These are development-evaluation figures only; they are not independent final-test estimates and must not be generalized to modern Indian insurance claims.

## Uncertainty

Discrimination is limited and the false-positive rate is high. Historical data and claim-time feature availability are uncertain. A flagged claim requires human review; a low score does not establish legitimacy.
