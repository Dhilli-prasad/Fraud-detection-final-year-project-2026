# InsureAI Step 12 chatbot architecture

```mermaid
flowchart LR
  U[User request] --> L[Language handler + deterministic intent router]
  L --> C[Schema collector / frozen prediction / calibrated SHAP / visual services]
  L --> R[Local RAG retriever]
  R --> E[Local multilingual embedder]
  E --> F[FAISS exact inner-product index]
  R --> G[Retrieved, untrusted evidence + source map]
  G --> H[Gemini Interactions API, disabled by default]
  H --> V[Response validator and citation allowlist]
  C --> T[Deterministic service-result templates]
  V --> O[Validated response schema]
  T --> O
  O --> S[Claim-scoped SQLite history]
```

The package is independent of Streamlit. Application services are injected: `ClaimPredictionService`, `ClaimExplanationService`, and `VisualClaimAssessmentService`. The saved metadata file `artifacts/selected_model/provisional_calibrated_model.json` declares 23 original claim inputs. It does not contain categorical allowed-value lists. The chatbot never fills missing values and requires an explicit confirmation flag before prediction/explanation.

## External model boundary

The Google Gen AI SDK is lazy-loaded. The API model comes from config/environment and defaults to the current documented `gemini-4-neon`. Requests use Interactions `store=false`, bounded retry, configured HTTP timeout, output cap, temperature, and top-p. API calls are disabled unless explicitly enabled; no paid request was made. Claim routes produce deterministic templates and do not send structured claimant values, registration values, or model outputs to Gemini. General RAG questions send only redacted text plus retrieved source excerpts.

The Interactions API response is asked for JSON, parsed, and validated for answer and cited source IDs. Every returned citation is mapped from the local retrieval result. No tools or arbitrary function calls are available. Generated prose cannot modify prediction, threshold, SHAP output, OCR status, or visual output.

## RAG boundary

`DocumentLoader` accepts bounded PDF, DOCX, TXT, and Markdown input, produces page/paragraph/section references, rejects unsupported/unreadable/empty files, and fingerprints original bytes. `DocumentRegistry` stores safe JSON metadata and identifies duplicate fingerprints. `TextChunker` keeps source boundaries, deterministic IDs, token estimates, overlap, and content hashes. The configured 400-token target is experimental; the chosen model supports 512 tokens and the chunker caps output accordingly.

Embeddings are local-only. FAISS `IndexFlatIP` searches normalized vectors, which is cosine-compatible. Index, chunk mapping, and manifest are saved separately; JSON is used for metadata rather than pickle. Index loading validates local checksums, version, vector count/dimension, and current document fingerprints. Do not point this loader at user uploads or untrusted index directories.

Retrieval is not enabled for answers until manually labeled retrieval evaluation is completed and `retrieval_evaluated` is explicitly set. No threshold has been selected. Missing index/model/relevant source results in `insufficient_knowledge`.

## Persistence and privacy

`ConversationManager` creates SQLite only when instantiated with an explicit path, keeps bounded claim/session-scoped history, supports deletion and retention purge, and prevents session reuse across claims. Structured claim fields are not persisted by default (`persist_claim_information=False`). User and assistant text is redacted before storage; claim identifiers remain in the local database to enforce scope and require host-level access control. The database is not encrypted by this implementation. Gemini server storage is disabled with `store=false`.

## Status and limitations

No Gemini key is configured. Optional libraries, embedding weights, vector index, and approved knowledge documents are absent. Step 10 and Step 11 model weights remain unavailable. No chatbot UI is included. The schema's category values and ranges are not saved in metadata and are not invented. See `CHATBOT_SECURITY_REPORT.md` and `KNOWLEDGE_BASE_REPORT.md`.
