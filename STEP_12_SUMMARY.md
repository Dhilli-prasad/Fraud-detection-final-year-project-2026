# Step 12 summary â€” Gemini + RAG multilingual chatbot

**Status:** partially complete. Software foundation, approved optional dependencies, and the licensed local embedding model are installed and smoke-tested. The verified insurance knowledge corpus, FAISS index, retrieval evaluation, and live Gemini calls remain pending or disabled.

## Repository and existing service review

- The workspace uses Python 3.12.10. No existing SQLite service was found. Step 12 adds a claim/session-scoped SQLite manager.
- The frozen prediction service reads a saved feature schema with 23 original inputs. Metadata has no allowed category lists or numeric ranges; the collector uses available schema fields and does not invent these constraints.
- The explanation service returns validated calibrated-probability Permutation SHAP output. TreeSHAP remains diagnostic-only.
- Existing visual claim service can expose Step 10 damage comparison and optional Step 11 registration results. Both trained model workflows remain unavailable.
- Frozen model, calibration, threshold, SHAP artifacts, and prior modules were not modified.

## SDK and dependency review

The current Google Python package is `google-genai` 3.12.0, and Google recommends its Interactions API for new applications. The configurable default `gemini-4-neon` is listed by current model documentation; the model name can be overridden. The client reads `GEMINI_API_KEY`, uses a timeout and bounded retries, classifies authentication/rate/API errors, caps generation, asks for JSON, validates parsed content and source IDs, and returns unavailable when disabled or unconfigured. `store=false` is set. No paid API call was made and API calls are disabled by default.

The approved optional profile in `requirements-chatbot.txt` is installed in Python 3.12.10: `google-genai 3.12.0`, `sentence-transformers 5.7.0`, `faiss-cpu 1.16.1`, `PyMuPDF 2.3`, `python-docx 1.2.0`, and `python-dotenv 1.2.4`, plus CPU `torch 2.16.0` and `transformers 5.27.1`. `pip check` passed. The install profile pulls the CPU PyTorch/Transformers stack; the E5 safetensors payload is about 471 MB.

## Knowledge base and multilingual model

No policy document content was found or ingested. Official IRDAI metadata lists a 2012 Motor Insurance Policyholder Handbook and 2016 e-Vahan Bima handbook, but the PDFs, page references, current applicability, and reproduction permissions need review. No insurer policy wording was verified. The source registry records metadata only; the RAG pipeline returns `insufficient_knowledge` until a manually labeled retrieval evaluation enables it.

`intfloat/multilingual-e5-small` was downloaded from the publisher to the ignored local model cache after confirming the model card MIT license. The safetensors payload is about 471 MB. The CPU runtime verified 384-dimensional, unit-normalized English and Telugu query embeddings. This does not measure retrieval quality or insurance-domain accuracy. The model card reports Telugu (`te`) on external Mr. TyDi results; those are not InsureAI results. Query/passages receive required `query:` / `passage:` prefixes. The suggested paraphrase multilingual MiniLM model is not selected because its model card lists 50 languages but not Telugu and limits input to 128 tokens.

## Implemented foundation

- PDF, DOCX, TXT, and Markdown loading with size/type/empty/unreadable checks, source fingerprinting, and page/paragraph/section references.
- JSON document registry with duplicate detection and explicit source fields; indexing refuses unapproved usage permissions.
- Configurable boundary-aware chunking with overlap and stable IDs; local-only lazy embedding service; normalized exact FAISS `IndexFlatIP`, JSON chunk metadata, manifest integrity, source fingerprint, and version checks.
- Retrieval top-k, optional threshold, duplicate removal, context cap, and source mapping. The threshold remains unset and answer generation is gated pending relevance labels.
- English, Telugu-script, mixed Telugu-English, and practical Romanized Telugu detection; deterministic intent routing and refusals.
- 23-field schema-driven claim collection, type checks, missing field detection, category allowlists only when actually supplied, and explicit user confirmation.
- Optional existing prediction and SHAP service integration. Deterministic numerical templates preserve actual values and the frozen threshold; no Gemini calculation and no risk tiers. Optional existing visual service integration returns actual statuses or explicit unavailable states.
- Structured response validation, untrusted evidence handling, citation allowlisting, deterministic fallback, privacy redaction, opt-in local structured claim persistence, and claim/session-scoped SQLite history/deletion/retention.
- No UI, MLOps, paid API call, model download, final-test access, or automatic claim rejection.

## Validation

Command: `.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --basetemp .pytest-tmp`

Result: **121 passed** (101 prior Step 1â€“11 baseline plus 20 Step 12 software tests). External SDK, model, FAISS, and service boundaries use mocks in focused tests. No actual Gemini, PDF/DOCX parser, embedding model, or FAISS installation was present for live evaluation. These passes do not establish chatbot accuracy or Telugu retrieval quality.

## Blockers and next work

The blocker list below records the status before the owner approved Step 12 activation and Step 13. The update after it supersedes items already completed.

1. Obtain project approval before installing optional packages, downloading the 471 MB embedding model, or enabling potentially paid Gemini calls.
2. Acquire current IRDAI and insurer documents and record their source dates, pages, jurisdiction, and usage permissions before ingestion.
3. Add and manually label English/Telugu/mixed/Romanized retrieval questions; measure Recall@k, MRR, citation correctness, groundedness, and language suitability before choosing a threshold and opening RAG answers.
4. Verify saved category allowlists/ranges or keep those constraints explicitly unavailable; do not invent them.
5. Connect approved initialized prediction/SHAP and visual services in the eventual application. Step 10/11 models remain untrained/unavailable.
6. Step 13 Streamlit integration had not started at that earlier status point.

## Approved activation update (2026-12-23)

This section supersedes the dependency/model approval blockers above. Step 12 activation was explicitly approved alongside Step 13.

- Installed `google-genai 3.12.0`, `sentence-transformers 5.7.0`, `faiss-cpu 1.16.1`, `PyMuPDF 2.3`, `python-docx 1.2.0`, and `python-dotenv 1.2.4`; dependencies include CPU `torch 2.16.0` and `transformers 5.27.1`. `pip check` passed.
- Downloaded the official `intfloat/multilingual-e5-small` model snapshot to ignored `artifacts/rag/model_cache/`. The publisher page lists MIT. A CPU runtime check encoded English and Telugu queries into unit-normalized 384-dimensional embeddings. This does not establish retrieval quality.
- Gemini remains configured with `GEMINI_API_ENABLED=false`. The key template is blank. No API request was made because paid calls require separate approval.
- No external insurance document was ingested. The publicly visible IRDAI handbook index has a site-wide â€œAll Right Reservedâ€ footer and no reviewed reuse grant. No permission conclusion was guessed. No FAISS index or retrieval evaluation exists; the RAG answer gate remains closed.
- Current software suite after Step 13 is 134 passing tests. See `STEP_13_SUMMARY.md` and `APPLICATION_TEST_REPORT.md`.
