# InsureAI local user guide

## Start the application

From the project root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit. The application does not need a Gemini key. Do not enable Gemini or add real private claim data to a shared workstation.

## Submit and assess a claim

1. Open **New claim submission**, enter a unique local claim ID and any known registration.
2. Enter the available fields from the source claim record. Category menus mirror the frozen model's training categories. Numeric inputs must be integers; the saved metadata supplies no numeric ranges.
3. Add optional before/after evidence. JPEG/PNG/WebP images are validated and limited to 12 MiB each.
4. Save the claim as a draft. The app reports missing required fields; it does not fill them.
5. Open **Claim risk assessment**, select the claim, review completeness and confirm the structured inputs.
6. Read the calibrated class-1 probability and binary research review recommendation. A flagged result is not fraud evidence and an unflagged result does not prove legitimacy.

## Review images and registration

The damage page uses existing service interfaces but reports `model_unavailable` until an authorized damage-specific checkpoint is trained. It does not draw synthetic boxes, infer unsupported severity, or estimate repair costs. The registration page supports manual entry/correction and local CPU OCR on manually cropped plate images. Automatic plate localization is unavailable. Every OCR result requires human confirmation; a mismatch is not a fraud finding.

## SHAP explanation

On **Explainable AI**, choose a claim with complete valid fields and click **Generate / refresh calibrated SHAP explanation**. The local computation lazily uses the validated Step 9 calibrated-probability PermutationExplainer method. It may take several seconds on CPU. Contributions describe model behavior and are not causal evidence.

## Assistant and source answers

Choose English, Telugu or automatic language handling on **AI insurance assistant**. The deterministic service can report missing information and model/service boundaries. Local RAG answers cite original InsureAI methodology documents only; policy, coverage, legal, regulatory, and claim-procedure answers remain unavailable. Gemini paid requests stay disabled by default. To configure a key, copy `.env.example` to `.env` and set `GEMINI_API_KEY` privately. Do not enable either Gemini gate without separate approval. A key alone does not verify model access for the account or region.

## History and reports

Claim history supports search, filtering, deletion, and actual-result Markdown/JSON exports. Registration values are masked in exports; direct evidence paths are omitted. Deleting a claim through the UI also removes its local image files and associated chatbot conversation history. The settings page can purge database records older than its configured retention period; evidence cleanup should be performed through claim deletion.

Claim files are local and unencrypted. The app has no login or production-grade access control. Use only synthetic or otherwise approved research records on this local prototype.

## Research page

Performance values come from saved development-evaluation artifacts. They are not final-test scores. The frozen model has limited discrimination and high review workload; the dashboard is a research interface only and cannot automatically reject claims.
