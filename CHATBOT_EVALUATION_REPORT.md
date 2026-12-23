# Step 12 evaluation report

## Software tests

The complete project suite passes **121 tests**. The 20 Step 12 focused tests cover deterministic language/intent routing, input validation, document size/type/empty checks, chunk IDs and limits, duplicate registry behavior, injected embedding normalization, E5 query/passage prefixes and actual token-limit enforcement, exact retrieval/citations, FAISS metadata/fingerprint checks through a fake index, missing/unavailable Gemini states, retry/authentication handling, citation allowlisting, schema collection, prediction/SHAP service boundaries, visual-model absence, cross-claim isolation, and deterministic fallback. Mock services are used only for software contract tests.

These tests do not establish Gemini quality, OCR/damage model performance, retrieval relevance, prediction accuracy, or bilingual answer quality.

## Retrieval/answer evaluation

The bilingual question file contains English, Telugu, mixed, and Romanized Telugu cases plus injection and automatic-rejection security cases. Relevance labels and expected insurance answers are intentionally unset until a reviewer verifies authoritative source documents. Consequently Recall@k, MRR, citation correctness, groundedness, language suitability, numerical consistency, intent accuracy, and response latency have no project measurements. Gemini was not called and the embedding model was not downloaded.

Do not enable retrieval answers until the question set has source-level relevance labels and the selected threshold is evaluated. Do not describe fake-interface tests as chatbot accuracy.
