# Step 12 knowledge-base report

**Availability:** no source document content has been ingested; there is no active searchable knowledge base. `knowledge_base/metadata/sources.json` and `topic_map.json` record source discovery and gaps only.

The official IRDAI listing identifies an English Motor Insurance Policyholder Handbook dated 2012-01-02 and an e-Vahan Bima (e-Motor Insurance Policies) handbook dated 2016-01-06. The listing is linked in the source registry. The PDFs, page references, current applicability, and reproduction permissions have not been reviewed, so neither file was downloaded or added to the index. Source: [IRDAI policyholder handbooks](https://old.irdai.gov.in/ADMINCMS/cms/frmGeneral_NoYearList.aspx?DF=HBKENG&mid=14.7.1).

There is no verified insurer policy wording in the workspace. Coverage, exclusions, timelines, and required documents vary by policy and insurer and must not be generalized into fabricated guidance. The knowledge base must ingest current official IRDAI materials and actual insurer policy documents only after source, jurisdiction, publication date, page references, copyright/usage permissions, and version are recorded.

| Topic | Current status |
|---|---|
| Motor fundamentals, claim procedure, documentation | IRDAI handbook listings only; content and permission review pending |
| Damage assessment | No authoritative policy source ingested; Step 10 model is untrained |
| Registration verification | No knowledge source; Step 11 OCR/detection evaluation is pending |
| Fraud-risk limitations, InsureAI methodology, SHAP | Project reports exist but are not yet staged/registered as knowledge documents |
| FAQs | No verified answer corpus |

Ingestion is available through `DocumentLoader`, `DocumentRegistry`, `TextChunker`, and `IndexBuilder`. `IndexBuilder` refuses to index sources without an explicit approved permission status. Do not include claimant records, restricted datasets, private research papers, API keys, or the sealed 1996 final-test data.
