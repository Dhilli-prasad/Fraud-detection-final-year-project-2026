# RAG methodology and evaluation plan

## Ingestion and chunking

Accepted types are PDF, DOCX, TXT, and Markdown. The loader enforces a configurable file-size cap, verifies text decodability, rejects unsupported formats and empty/unreadable documents, records a SHA-256 fingerprint, and preserves PDF page numbers plus DOCX paragraph/table row and heading context. Scanned PDFs without text return an explicit unreadable/no-text condition; OCR is not silently run.

Chunks preserve source section boundaries. The proposed target is 400 tokens with 60-token overlap, both experimental. `intfloat/multilingual-e5-small` truncates at 512 tokens and uses `query:` / `passage:` prefixes; chunk configuration must remain at or under that actual model limit. Each chunk includes stable ID, source ID, section/page reference, estimated token count, and content hash.

## Embeddings and index

The initial candidate is `intfloat/multilingual-e5-small`, 384 dimensions, 512-token maximum, MIT license, 117.6M parameters, CPU-capable architecture. Its official model card identifies Telugu (`te`) in reported Mr. TyDi benchmark columns; those are external model-card results, not InsureAI evaluations, and do not establish insurance-domain quality. The safetensors checkpoint is about 471 MB. No model was downloaded. [Model card](https://huggingface.co/intfloat/multilingual-e5-small).

The requested `paraphrase-multilingual-MiniLM-L12-v2` is a secondary candidate: Apache-2.0, 384 dimensions, max sequence length 128, and 50 listed languages, but its model card's language list does not identify Telugu. It is therefore not selected as the default for this bilingual project. [Model card](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2).

Vectors are L2 normalized and indexed with FAISS CPU `IndexFlatIP`, yielding exact inner-product search equivalent to cosine for normalized vectors. Chunk metadata is JSON, not pickle. The FAISS file is accepted only from the application-managed local directory after integrity, version, source fingerprint, and dimension checks. No index or metadata is currently present.

## Relevance and citation policy

The relevance threshold is unset because no manually labeled evaluation exists. `RagPipeline` returns `insufficient_knowledge` unless retrieval evaluation is explicitly enabled. The retrieval helper supports top-k, optional similarity filter, duplicate chunk removal, context-size cap, and source citation mapping. Gemini source IDs are constrained to IDs actually returned by retrieval; citations are not generated from model prose.

Evaluation uses manually labeled relevant source IDs and expected answers. Report Recall@k, MRR, citation correctness, groundedness, bilingual suitability, latency, and unsupported-question behavior. Measure English, Telugu script, mixed-language, and Romanized Telugu separately. No retrieval metric is currently available. External model-card benchmark results are not project results.
