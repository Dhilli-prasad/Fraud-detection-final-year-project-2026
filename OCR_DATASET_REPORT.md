# Step 11 dataset and access review

**Reviewed:** 2026-12-23. No data or weights were downloaded. Public figures below are source-reported, not local counts.

## Recommendation

Do not train on a dataset until its source license, vehicle-image use, annotation terms, and redistribution/storage conditions are recorded. For a first detector experiment, seek a dataset that explicitly permits research use and provides plate bounding boxes in an importable format. OCR needs registration-string ground truth; a bounding-box-only dataset cannot measure transcription accuracy.

| Candidate | Verifiable information | Annotation / coverage | Size and suitability |
|---|---|---|---|
| Indian_LPR research dataset | Paper authors report legal reasons prevent public release. Research paper: [arXiv](https://arxiv.org/abs/2111.06054); project [repository](https://github.com/sanchit2843/Indian_LPR). | Paper reports 16,192 images, 21,683 plates, four-point plate boxes and character labels. Strong Indian-format/OCR research fit if access is granted. | No public downloadable archive or license. **Blocked** pending written permission. |
| Roboflow Universe `labview` Indian_license_plate | Dataset page displays CC BY 4.0: [project page](https://universe.roboflow.com/labview-86hnw/indian_license_plate-mww3v). Check the current page and export terms before use. | One `LicensePlate` detection class. Page reports version 1 with 2,587 images and 5,412 images across project versions. OCR transcription labels were not established. | Image archive size not published in the reviewed page. Potential detector-only smoke candidate; version and source provenance require review. |
| DataCluster Indian Number Plates | [Kaggle listing](https://www.kaggle.com/datasets/dataclusterlabs/indian-number-plates-dataset) and [publisher repository README](https://github.com/datacluster-labs/Indian-Number-Plates-Dataset). | README describes 20,000+ HD images across 700+ Indian villages/cities, manual checks, and COCO, YOLO, Pascal VOC, and TFRecord formats for the full dataset. OCR text-label availability is not sufficiently verified. | Kaggle account overview reports 156 MB, but this is not verified as the full authorized archive. Full access is described as contact/request based (`sales@datacluster.ai`). License/usage terms must be confirmed directly before download. |
| Kagarsai Indian License Plates with Labels | [Kaggle listing](https://www.kaggle.com/datasets/kedarsai/indian-license-plates-with-labels). | Listing title indicates labels; authoritative annotation schema, OCR ground truth, source provenance, and usable split were not verified. | No independently verified license or size. Do not use until the publisher's terms and label semantics are confirmed. |

The paper's private dataset is the strongest research match but not currently actionable. Roboflow is the most immediately inspectable detector candidate due to the displayed CC BY 4.0 term, but it must not be treated as OCR training data without actual transcripts. DataCluster may offer broader Indian scene coverage, but access and legal terms remain unresolved. These datasets are not interchangeable and reported counts may refer to different versions.

## CarDD acquisition clarification

CarDD is the vehicle damage dataset used by Step 10, not a registration OCR dataset. Its authorization and image data must not be repurposed for plate OCR without explicit permission covering that use. The project records no CarDD authorization. Do not use a third-party mirror as a substitute for permission.

## Required access procedure

1. Open the publisher's official project page and read its current license and access terms.
2. If download is gated, contact the named dataset publisher/research authors from an institutional email. Request research access for the InsureAI final-year project, describe plate detection/OCR as the intended task, specify whether results/checkpoints will be shared, and ask for the dataset license, redistribution rules, retention/deletion requirements, and written permission to train models.
3. Save the reply and license in the private project record. Record dataset version, source URL, acquisition date, license, split manifest, annotation schema, and a cryptographic archive hash. Do not put personal correspondence or private keys in the repository.
4. Ask for approval before downloading a large archive or weights. Keep the original split and group images by vehicle/source before any project-specific split; never mix near-duplicate views across train and validation.
5. Audit only authorized training and validation data. Keep any official test split sealed until the approved final evaluation.

For Indian_LPR, use the authors' contact listed by the paper/repository and request written access; no public self-service download or blanket license was verified. Do not bypass that restriction.
