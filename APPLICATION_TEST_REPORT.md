# Application test report

**Environment:** workspace `.venv`, Python 3.12.10, Windows x64, Streamlit 1.69.0.  
**Scope:** existing suite plus Step 13 storage, service-status, frozen-model metadata, missing-service, report privacy, and Streamlit AppTest checks.

## Software suite

Command:

```powershell
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --basetemp .pytest-tmp
```

Result: **134 passed**. An earlier run caught a real ClaimStore update defect that cleared a previously saved registration when an update omitted the field; the UPSERT now preserves the value. A test expectation for malformed image bytes was corrected to match the existing validator's `corrupted_image` status. The final suite also checks fitted categorical allowlists, private image validation/path containment, manual registration provenance, review counts, ten-page registry, and deterministic chatbot fallback with Gemini disabled.

## Integration checks

- Streamlit AppTest imported and rendered the Overview page with an empty test-local database.
- Frozen prediction service loaded the existing selected model artifact. A one-record smoke check used an actual row from the 1994 development training split; output status was `ok`. This was not stored, reported as a model metric, or run against the final test data.
- Calibrated SHAP explanation returned 23 validated feature contributions and reconstructed the calibrated probability with absolute residual `4.86e-17` on that same permitted development row.
- Missing damage and plate-specific checkpoints were reported unavailable. No inference artifacts or synthetic bounding boxes were produced.
- Gemini remained disabled; no API call was made. The embedding model's offline CPU runtime encoded English and Telugu strings into a 2 × 384 normalized matrix. This was not a retrieval-quality evaluation.
- `pip check`: no broken requirements.

## Local HTTP startup

Command (loopback only; local temporary database):

```powershell
$env:INSUREAI_CLAIM_DB = '.pytest-tmp\streamlit-smoke.sqlite3'
.\.venv\Scripts\python.exe -m streamlit run app.py --server.headless=true --server.port=8765 --server.address=127.0.0.1 --server.enableCORS=false --server.enableXsrfProtection=false
```

Observed: Streamlit started on `127.0.0.1:8765`; Python `urllib` received HTTP **200** with `text/html; charset=utf-8` and Streamlit bootstrap markup. The process was stopped after the request. Gemini remained disabled.

## Not validated

- Browser visual/accessibility review across device sizes.
- RAG relevance or answer quality (no permission-reviewed corpus/index).
- Gemini behavior (paid API approval not granted).
- Damage detection or OCR model performance (required training data/weights absent).
- Production security, authentication, encryption, or real claims.
- Step 14 final evaluation.
