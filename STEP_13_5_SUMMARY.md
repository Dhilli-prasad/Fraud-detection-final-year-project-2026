# Step 13.5 — AI runtime activation and integration

**Status:** Partially activated. Existing app and research implementations were reused. Step 14 was not started.

## Runtime and dependencies

- Python 3.12.10 x64; CPU-only PyTorch 2.16.0 and torchvision 0.29.2. `torch.cuda.is_available()` returned false. Available RAM at the final runtime check was 2.26 GiB; free workspace disk was 68.42 GiB. The existing `intfloat/multilingual-e5-small` model snapshot was preserved. E5 and OCR models were loaded in separate processes, not together.
- Installed: EasyOCR 1.7.2, PyTorch 2.16.0, torchvision 0.29.2, OpenCV headless 4.14.0.94, scikit-image 0.26.0, python-bidi 0.6.12, shapely 2.2.0, pyclipper 1.4.0, ninja 1.13.2, Google Gen AI SDK 3.12.0, sentence-transformers 5.7.0, FAISS CPU 1.16.1, Transformers 5.27.1, python-dotenv 1.2.4, PyMuPDF 2.3, python-docx 1.2.0, and Streamlit 1.69.0. `pip check` reported no broken requirements.
- Optional OCR dependencies were installed using `requirements-ocr-cpu.txt`; the existing PyTorch version was retained.

## Gemini

Google's current model catalog lists `gemini-4-neon`; Google documents the Interactions API and supports stateless requests with `store=false`. This verifies public catalog/documentation presence only. Account and region access cannot be verified without a live request. No API request was made and no paid request occurred. The app uses `GEMINI_API_KEY` loaded from a local `.env`, but never reports key contents or presence. Both `GEMINI_API_ENABLED` and `GEMINI_PAID_CALLS_APPROVED` default to `false`; both must be true before the client sends a request. Separate project-owner approval for paid requests remains required.

Manually configure the key: copy `.env.example` to `.env`, set `GEMINI_API_KEY` in a private local editor, leave both call gates false, and restart the local app. Do not paste the key into chat, source, reports, or logs. After separate approval, account/model access must still be verified by an actual request. The planned bounded English, Telugu, mixed-language, unavailable-visual-model, exact-number, unsupported-policy, and prompt-injection workflow is in `GEMINI_EVALUATION_PLAN.md` and `tests/data/gemini_bounded_evaluation.json`.

## Knowledge base and actual retrieval results

The index contains three original project-authored methodology documents, three chunks/vectors, 384 dimensions, FAISS `IndexFlatIP`. The local document registry records project-authored permission. The existing multilingual E5 model uses its `query:` and `passage:` prefixes through the existing `EmbeddingService`. No external insurance publications were ingested because public availability did not establish reuse permission. The documents contain no private data or final-test information.

Ten manually reviewed questions (six English, three Telugu, one mixed) returned their relevant registered source at rank one: Recall@1 = 1.00, Recall@3 = 1.00, Recall@5 = 1.00, MRR = 1.00. Citation mappings were correct for 10/10 retrieved responses. These are actual results on a small, hand-authored smoke set, not broad retrieval or answer-quality evidence. Details: `reports/rag/STEP_13_5_RETRIEVAL_EVALUATION.md`. Policy, coverage, claim procedure, legal, and regulatory requests are refused unless authoritative supporting evidence is added with permission.

## EasyOCR and UI inference

EasyOCR 1.7.2 and the official `english_g2.pth` recognition weight were installed for CPU recognition only. The upstream EasyOCR source repository is Apache-2.0 and its official Model Hub lists the English recognition asset. The weight file is 15,143,997 bytes and matched the upstream configured MD5. No plate detector or CRAFT weights were installed. No automatic plate localization is available.

Actual inference used the existing `RegistrationReader` manual-crop path with a non-sensitive synthetic image rendered with known text `ZZ99ZZ9999`. It returned `E2997799997`, confidence 0.3139818741, status `low_confidence`, and `manual_confirmation_required=true`. The result is incorrect; the registration page requires a reviewer correction/confirmation. This is a single synthetic software/runtime smoke check, not evidence of real-plate accuracy or generalization. No authorized real vehicle crop was available.

## Application integration and security

- Existing Streamlit registration and assistant pages use the activated manual OCR service and local methodology RAG service. Actual RAG retrieval returned cited source references; English and Telugu preference inputs reached the existing chatbot service with the requested language code. With Gemini disabled, responses use the deterministic evidence fallback. The fallback may include source excerpts in English; Telugu answer quality has not been evaluated.
- Existing claim-scoped isolation, report generation, and deterministic missing-damage/plate-model fallbacks remain. Deleting a claim now removes its claim row, associated private images, and all chatbot conversation rows attached to that claim. A regression test covers this cleanup.
- Streamlit configuration binds to `127.0.0.1`. A local run returned HTTP 200 for `/` and `/_stcore/health`.
- Upload validation keeps the existing size/type/image checks and path containment. SQLite uses parameterized queries and claim-scoped lookup. Exceptions shown by the service pages use exception type rather than exception contents. There is no authentication or encryption; claim fields, OCR text, images, and SQLite data are unencrypted. Retention/deletion is not secure erasure because SQLite WAL pages, filesystem history, and backups may remain. Restrict OS access and do not expose the app publicly.

## Validation

- Full software suite: **139 passed** using the workspace-local temporary directory. Software tests do not measure OCR recognition quality or Gemini response quality.
- Actual RAG service check: English and Telugu input produced cited deterministic fallback responses; policy-topic scope gate returned insufficient knowledge.
- Actual OCR check: one manually cropped synthetic image produced the incorrect low-confidence output above.
- Actual Gemini request: none. Actual Streamlit localhost startup: HTTP 200.
- Frozen tabular model and SHAP artifacts were not changed. The 1996 final-test dataset was not accessed. Step 10 damage model and Step 11 plate detector remain unavailable. Step 14 remains pending.

## Commands

Run from the workspace root in PowerShell:

```powershell
# Install only the approved optional CPU OCR profile (PyTorch is not pinned/upgraded here).
.\.venv\Scripts\python.exe -m pip install -r requirements-ocr-cpu.txt

# Verify dependency consistency.
.\.venv\Scripts\python.exe -m pip check

# Rebuild the project-authored methodology index with cached E5 weights only.
.\.venv\Scripts\python.exe scripts\step_13_5_build_methodology_rag.py

# Run the complete software suite with workspace-local temporary files.
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --basetemp .pytest-tmp

# Start the prototype on loopback only.
$env:INSUREAI_CONVERSATION_DB = 'tmp\conversations.sqlite3'
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true
```

The package install command is recorded for reproducibility; it was already run in this approved task. Do not enable either Gemini call gate without separate approval.

## Official references

- [Google Gemini model catalog](https://aistudio.google.com/docs/models)
- [Google Interactions API documentation](https://aistudio.google.com/docs/interactions-overview)
- [EasyOCR repository license](https://github.com/JaidedAI/EasyOCR/blob/master/LICENSE)
- [EasyOCR official model hub](https://www.jaided.ai/easyocr/modelhub/)
