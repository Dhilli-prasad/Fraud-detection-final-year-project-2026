# Step 3 — Dataset guide

This guide records source research for InsureAI. The tabular Kaggle archive
described below is now present in the workspace and has been inspected locally;
all other dataset counts remain source-reported rather than locally measured.
Re-check current access terms before future use.

## Recommendations at a glance

| Category | Recommended starting point | Main use | Important caveat |
|---|---|---|---|
| A — tabular auto fraud | [Kaggle: Vehicle Insurance Fraud Detection](https://www.kaggle.com/datasets/khusheekapoor/vehicle-insurance-fraud-detection) | Claim-level binary-label EDA and later baseline research | Historical 15,420-row benchmark; claim amount and images are not documented |
| B — damage vision | [CarDD authors' project page](https://cardd-ustc.github.io/) | Damage object detection and segmentation | Request permission before downloading; damage-only; no verified before/after pairs or severity classes |
| C — Indian plate OCR | [VisionPlate_ANPR, IEEE DataPort](https://ieee-dataport.org/documents/visionplateanpr-indian-vehicle-classification-license-plate-detection-and-ocr-dataset) | OCR evaluation with text sequences; plate/vehicle detection labels | 6.57 GB of archives; IEEE account/subscription access; get approval before downloading |

These are separate datasets with different tasks and labels. Do not join their
records or treat damage/plate observations as proof of fraud. Do not create a
fraud probability without sufficient structured claim data and a separately
validated model.

## Local acquisition and verification — carclaims

The archive `datasets/raw/insurance_claims/vehicle-insurance-fraud-detection.zip`
was present in the workspace during Step 3.2. Its size (357,341 bytes) matches
the [Kaggle mirror's version 1 metadata](https://www.kaggle.com/datasets/khusheekapoor/vehicle-insurance-fraud-detection).
ZIP integrity verification passed; it contains `carclaims.csv` (3,693,324
bytes). The archive was not modified; the CSV was extracted separately to
`datasets/processed/insurance_claims/carclaims.csv`.

The locally inspected CSV contains **15,420 rows and 33 columns**. Its target
is named `FraudFound` with `No` and `Yes` values, unlike the `FraudFound_P`
label name documented by the related [Shivam Bansal Kaggle card](https://www.kaggle.com/datasets/shivamb/vehicle-claim-fraud-detection).
Always use the actual extracted file's header. Local EDA reports 14,497 `No`
and 923 `Yes`, a 15.71:1 class ratio. The full actual column list and data
quality results are recorded in [DATASET_AUDIT.md](./DATASET_AUDIT.md).

The Kaggle card labels the archive CC0 1.0 and says the dataset is provided by
Angoss Knowledge Seeker. Kaggle source pages are available publicly, but an
unauthenticated download request did not return the archive; this local copy's
exact acquisition path cannot be independently authenticated. The public
archive size and contents are consistent with the card. Do not treat that
consistency as proof of an insurer's original provenance.

## Dataset A — labeled auto insurance fraud claims

### Vehicle Insurance Fraud Detection (`carclaims`)

- **Original/source page:** [Kaggle dataset card](https://www.kaggle.com/datasets/khusheekapoor/vehicle-insurance-fraud-detection), which attributes the automobile claims data to Angoss Knowledge Seeker. For feature-family detail, see this [secondary data dictionary/reproduction](https://github.com/Break-Through-Tech/LexisNexis-1B-detecting-fraudulent-insurance-claims/blob/main/data/data_dictionary.md); verify everything against the downloaded source archive.
- **Download:** [Kaggle dataset download](https://www.kaggle.com/datasets/khusheekapoor/vehicle-insurance-fraud-detection/download?datasetVersionNumber=1).
- **License shown on source card:** CC0 1.0 Public Domain. Confirm the current card and source terms at download time.
- **Publisher-reported size:** 15,420 records: 14,497 legitimate and 923 fraud-positive. The Kaggle archive metadata reports 357,341 bytes. These figures have not been independently recomputed here.
- **Format:** Kaggle distributes a ZIP archive. Inspect its contents after download; do not assume column names or encodings before examining the actual file.
- **Labels:** `FraudFound_P`, according to Kaggle-derived project/source descriptions; 923 positive labels in the Kaggle card.
- **Feature families documented in Kaggle-derived project/source descriptions:** accident timing/location, vehicle make/category/value, policy type and timing, driver demographics/rating, fault, previous claims, witness/police-report indicators, and claim timing. Those descriptions report 32 input features. A claim amount feature is not documented in the source card.
- **Suitability:** Best practical starting point among the reviewed public tabular candidates for a reproducible binary-label exercise. It has vehicle-specific rows and a fraud outcome column.
- **Limitations:** Label provenance and adjudication criteria are not explained in enough detail to establish a universally valid fraud truth. The rows are historical and may not transfer to Indian policies, current insurer workflows, or contemporary fraud patterns. There are no paired vehicle images. Missing amount/coverage of policyholder data must be confirmed from the actual archive. `FraudFound_P` indicates an outcome, not proof about a new claim.
- **Access:** Kaggle account and acceptance of the source's terms may be needed. Kaggle CLI downloads require the user's own Kaggle credentials; never put credentials in the repository.

### Smaller, mixed-line alternative — `insurance_claims.csv`

- **Original record:** [Mendeley Data, DOI 10.17632/992mh7dk9y.2](https://data.mendeley.com/datasets/992mh7dk9y/2); Kaggle mirror: [Insurance Claims](https://www.kaggle.com/datasets/mexwell/insurance-claims).
- **Download:** [Kaggle download archive](https://www.kaggle.com/datasets/mexwell/insurance-claims/download?datasetVersionNumber=1) or the Mendeley record.
- **License shown by the Kaggle mirror:** CC BY 4.0. Follow the citation/attribution requirements and verify the upstream Mendeley terms.
- **Publisher-described format/features/label:** `insurance_claims.csv`; fields include examples such as `months_as_customer`, `age`, and `policy_number`; target is `fraud_reported`. The description says records may combine vehicle, property, and personal-injury insurance. The Kaggle ZIP metadata reports 68,984 bytes.
- **Record count:** Not established by the primary Mendeley page inspected for this guide; measure it from the downloaded original rather than relying on mirrors.
- **Suitability:** A possible secondary EDA comparison dataset, not the preferred auto-only benchmark.
- **Limitations:** Mixed insurance lines, sparse public data provenance/labeling details, possible sensitive quasi-identifiers, and no linked images. Do not assume it is an auto-claim dataset just because some records describe vehicles.
- **Access:** Kaggle login may be required for the mirror. Mendeley access is via the dataset record; inspect its current terms and files before use.

## Dataset B — vehicle damage images

### CarDD — Car Damage Detection Dataset

- **Original source/download:** [Authors' CarDD project page](https://cardd-ustc.github.io/); [research paper](https://arxiv.org/abs/2211.00945); [DOI](https://doi.org/10.1109/TITS.2023.3258480).
- **Download URL:** The authors' page links to a [Google Drive archive](https://drive.google.com/file/d/1bbyqVCKZX5Ur5Zg-uKj0jD0maWAVeOLx/view?usp=sharing), but requires the [CarDD licensing form](https://cardd-ustc.github.io/docs/CarDD_license.pdf) to be completed and sent to the authors before access.
- **License/conditions:** Authors state that the dataset belongs to PIC Lab, requires prior consent for scientific research, and requires prior authorization for commercial use. Source images are subject to Flickr/Shutterstock rights. Do not treat this as an unrestricted permissive license or redistribute it.
- **Publisher-reported contents:** 4,000 high-resolution damaged-car images and more than 9,000 instances. Six damage categories: dent, scratch, crack, glass shatter, lamp broken, and tire flat.
- **Format/labels:** The paper describes image-level classification and object detection/instance segmentation annotations, including bounding boxes and masks with damage categories. The public page links an archive but does not publish an archive size; inspect its actual annotation files after approved access.
- **Suitability:** Strongest reviewed source for damage-type localization and segmentation. YOLO conversion may be possible from bounding boxes, but use the authors' original files as immutable inputs and record any conversion separately.
- **Limitations:** It contains damage imagery, not verified genuine/undamaged before-and-after image pairs. It does not provide verified severity classes named Minor/Moderate/Severe. Damage presence/type is not evidence of fraud. The source rights and permission process constrain use.
- **Access:** Prior consent via the authors' licensing form. Ask before requesting or downloading the archive.

### Small smoke-test alternative — COCO Car Damage Detection Dataset

- **Source:** [Kaggle dataset card](https://www.kaggle.com/datasets/lplenka/coco-car-damage-detection-dataset).
- **Download:** [Kaggle ZIP](https://www.kaggle.com/datasets/lplenka/coco-car-damage-detection-dataset/download?datasetVersionNumber=1).
- **License shown on Kaggle:** CC0 1.0; independently verify image-level provenance/rights before redistribution.
- **Publisher-reported contents:** 80 images total; train 59, validation 11, test 8; Kaggle reports a 15,120,245-byte archive. COCO JSON annotations include a general damage category and five damaged-part categories (headlamp, front bumper, hood, door, rear bumper) for the documented train/validation sets.
- **Format:** JPEG/PNG image folders and COCO JSON annotation files (check actual archive).
- **Suitability:** Small utility/annotation-parser smoke-test dataset only.
- **Limitations:** Very small; test annotations are not described on the card; all described examples are damaged; no genuine before/after pairs or supported Minor/Moderate/Severe labels. It should not be used to claim robust research performance.
- **Access:** Kaggle login may be required.

## Dataset C — Indian vehicle registration / number-plate OCR

### VisionPlate_ANPR

- **Source:** [IEEE DataPort dataset record](https://ieee-dataport.org/documents/visionplateanpr-indian-vehicle-classification-license-plate-detection-and-ocr-dataset).
- **Download:** The record offers two archives: [OCR crops (2.72 GB)](https://ieee-dataport.org/documents/visionplateanpr-indian-vehicle-classification-license-plate-detection-and-ocr-dataset) and [YOLOv8 detection data (3.85 GB)](https://ieee-dataport.org/documents/visionplateanpr-indian-vehicle-classification-license-plate-detection-and-ocr-dataset). The record's files section requires login. IEEE DataPort's [access instructions](https://ieee-dataport.org/help/accessing-dataset-ieee-dataport) describe signing in and subscribing to access dataset files; confirm the current account/subscription requirements.
- **License shown on record:** Creative Commons Attribution 4.0 (CC BY 4.0). Cite the authors and check any file-specific terms before use.
- **Publisher-described contents:** Indian commercial vehicle/plate imagery; YOLOv8 vehicle and plate bounding boxes with `train`, `valid`, and `test` splits; OCR plate crops with corresponding ground-truth text sequences, including clean and synthetically degraded sets.
- **Counts/format:** Record reports archive sizes totaling 6.57 GB, but no image/plate/sequence count was available in the inspected record. The detection archive is YOLO-formatted; OCR archive contains image crops and text sequences. Confirm exact internal structure after authorized download.
- **Suitability:** Best reviewed candidate for Indian plate OCR evaluation because the publisher describes text ground truth and detection annotations. Begin evaluation with pretrained OCR as planned; this dataset does not require training a new OCR model by default.
- **Limitations:** Large download; representativeness and split independence still need local audit. Synthetically degraded images are not the same as naturally captured low-quality images. Plate strings are sensitive identifiers; restrict access, avoid logging/outputting full plate values, and follow privacy requirements. The dataset grants no access to private registration or insurance records.
- **Approval:** Do not download until the user approves the multi-gigabyte data and confirms IEEE DataPort access.

### IND-VNP — useful image-condition supplement, not verified OCR ground truth

- **Source:** [IEEE DataPort record](https://ieee-dataport.org/documents/ind-vnp-indian-vehicle-and-number-plate-image-dataset).
- **Publisher-reported contents:** 28,864 images (12,858 raw and 16,006 Gaussian-blurred), 3.05 GB ZIP; class concepts include `Number-Plates`, vehicle types, rotated/distant vehicles, and mixed scenes.
- **Format:** JPEG/PNG, AVI, CSV, and ZIP formats are listed. Images are organized by class folders.
- **License discrepancy:** The record header links to CC BY 4.0 while its body says CC BY-NC-SA 4.0. Resolve the conflict with the authors before use.
- **Labels/access:** Class-folder labels support broad category exploration; no plate transcription ground truth or plate bounding boxes were established from the inspected description. IEEE login/subscription access appears necessary.
- **Suitability/limitations:** Potential robustness/condition exploration only, not text-level OCR accuracy evaluation unless the downloaded version contains verified transcriptions. The blurred set is derived from the raw collection, so near duplicates or source-image overlap across splits must be checked.

### Not recommended until files are verifiably available — Hugging Face Indian ANPR OCR corpus

- **Card:** [thundarstrom/indian-anpr-ocr-corpus](https://huggingface.co/datasets/thundarstrom/indian-anpr-ocr-corpus).
- The card claims 18,537 Indian-format plate crops, `gt.txt` text labels, train/validation/test splits, and CC-BY-4.0. However, the inspected repository page stated that the dataset was **currently empty**, showed no license in its repository metadata, and listed only about 2.33 kB total size. These contradictions mean those card claims cannot be treated as verified files. Do not select or download it for evaluation until the actual data files, license, labels, and splits are present and checked.

## Before-and-after and severity findings

None of the recommended sources was verified to contain authentic before-and-after photographs of the **same identified vehicle**. A filename match or similar-looking vehicle is not proof of identity. The reviewed CarDD source labels damage type/location but not validated Minor/Moderate/Severe claim severity. Do not fabricate pairings or severity labels; report these as unmet data needs.

## Download workflow (approval first for large/controlled data)

1. Review the dataset license, source terms, and privacy conditions; keep the source URL and citation in `datasets/metadata/`.
2. Obtain user approval before any large archive. In particular, VisionPlate's archive sizes total 6.57 GB; IND-VNP is 3.05 GB; CarDD access requires author permission.
3. Download manually from the source site or using its official CLI only after access is authorized. For Kaggle, install/configure the Kaggle CLI with credentials stored outside the repository; never paste tokens into source files, command history, or reports. Example for Dataset A (run only after confirming license/access):

   ```powershell
   python -m pip install kaggle
   kaggle datasets download -d khusheekapoor/vehicle-insurance-fraud-detection `
     -p .\datasets\raw\insurance_claims
   ```

   Extract the ZIP to a separate directory under `datasets/processed/`; keep
   the original archive intact in `datasets/raw/`. Authentication instructions
   are on Kaggle's account/API documentation and require your own account.
4. Save the original archive unchanged under the matching `datasets/raw/` category. Record version/date, source, license, archive checksum, and acquisition method in local metadata.
5. Extract only to a separate working location under `datasets/processed/`; keep source files immutable. Do not commit raw/private datasets.
6. Run the provided EDA/image-profile tools locally and review the generated leakage and data-quality reports before any Step 4 split or modeling plan.
