# InsureAI research methodology

This original project-authored document describes the experimental system. It is not an insurance regulation, policy contract, legal interpretation, or insurer-specific claim procedure.

## Prediction model

The frozen tabular research candidate is XGBoost with sigmoid probability calibration. It consumes the project’s existing 23-field claim schema. The model and preprocessing artifacts are frozen; chatbot or visual services do not retrain or alter them.

## Leakage-aware development

The documented development design uses chronological data partitions. The 1994 partition is used for training and the 1995 partition for validation/model selection. Data availability at historical claim time and the suitability of historical records for modern claims remain uncertain. The final evaluation partition is excluded from this knowledge base and from runtime retrieval.

## Scope and limitations

This system is a research prototype. Its probability is a model score, not proof of fraud, and it must not automatically reject an insurance claim. Model performance is limited and false positives are high. Human review is required. This document does not describe policy benefits, exclusions, filing deadlines, required documents, or regulatory obligations.
