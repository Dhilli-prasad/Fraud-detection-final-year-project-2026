# Step 13.5 RAG retrieval evaluation

The local index contains three original InsureAI methodology documents and three FAISS vectors (one chunk per document). They contain no claimant/private data and no final-test information. Each registry entry records `approved` because the project authored these documents. No external insurance publication was ingested.

The existing `intfloat/multilingual-e5-small` model encoded 10 manually reviewed questions: six English, three Telugu, and one mixed Telugu-English. Relevant source IDs were assigned by checking each question against the source text. The retrieved source references matched their registered source IDs in all cases.

| Metric | Actual result |
|---|---:|
| Recall@1 | 1.00 (10/10) |
| Recall@3 | 1.00 (10/10) |
| Recall@5 | 1.00 (10/10) |
| MRR | 1.00 |
| Citation mapping correctness | 1.00 (10/10) |

This is a small, hand-authored retrieval smoke evaluation on three short documents. It does not establish broad or independent retrieval quality, answer accuracy, or Gemini quality. Insurance policy, coverage, claims-process, legal, and regulatory answers remain unsupported; the methodology scope gate withholds retrieval for queries outside the project-methodology topic set.
