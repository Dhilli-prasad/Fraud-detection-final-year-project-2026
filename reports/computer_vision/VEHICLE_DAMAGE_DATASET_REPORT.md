# Vehicle-damage dataset report

## Local audit result

The repository currently contains only dataset scaffolding. The automated audit of the approved development scope found:

| Split / item | Locally audited result |
|---|---:|
| Train images | 0 |
| Validation images | 0 |
| Valid bounding boxes | 0 |
| Train/validation class counts | Not measurable |
| Exact cross-split duplicate groups | 0 observed because there are no images |
| Near-duplicate cross-split pairs | 0 observed because there are no images |
| Group leakage | Not measurable; no group manifest is present |
| Annotation sample visualizations | None |
| Final test split inspected | No |

The zero duplicate count is **not** evidence that the publisher's dataset is duplicate-free. No images were available to compare. The machine-readable result is [dataset_audit.json](dataset_audit.json); it deliberately records `dataset_unavailable` and `test_split_deferred`.

## Selected source: CarDD

The [CarDD authors' project page](https://cardd-ustc.github.io/) and [research paper](https://arxiv.org/abs/2211.00945) report:

- 4,000 high-resolution damaged-car images and over 9,000 labeled instances.
- Six damage categories in the paper's listed order: dent, scratch, crack, glass shatter, tire flat, and lamp broken.
- Original train/validation/test image counts of 2,816 / 810 / 374, respectively.
- Object detection and instance-segmentation annotations, including bounding boxes and segmentation information.

These are **publisher-reported** values. None of the counts, category frequencies, split overlap, file integrity, image resolution, annotation coverage, or class balance has been verified against a local archive. In particular, per-class instance counts are unavailable.

The authors' [license form](https://cardd-ustc.github.io/docs/CarDD_license.pdf) requires prior consent for scientific research; commercial use requires separate authorization. The images are subject to Flickr/Shutterstock rights. The Google Drive link on the official page is not treated as an unrestricted public license. No download was attempted. Obtain written authorization before acquiring the archive; do not redistribute images or derived archives.

## Format and conversion policy

The paper describes COCO-consistent object and segmentation annotations. The archive's exact file names and directory structure are not yet confirmed. After permission, inspect the archive and set explicit train and validation COCO/image paths rather than assuming a folder layout.

The converter:

- validates referenced images, categories, IDs, dimensions, and boxes;
- preserves original COCO JSON and images;
- copies source images to separate processed folders;
- writes one YOLO normalized bounding-box row per object;
- retains polygons only in the original COCO files, because the current detector is box-based;
- refuses to interpret absent annotations as negative examples without an explicit annotation-completeness confirmation;
- refuses final-test conversion unless the caller explicitly opts in after settings are frozen.

Audit coverage includes image decoding, annotation-file coverage, invalid boxes/class IDs, per-split instance counts, resolution bounds, exact hashes, perceptual near-duplicates, and optional vehicle/event group overlap. The `vehicle_damage_image_groups.template.csv` schema uses `image_path` values like `train/example.jpg` and non-identifying opaque group IDs. Missing group metadata is reported as an unresolved split-leakage limitation.

## Before/after pairs and severity

CarDD has not been verified to contain authentic before/after photos of the same identified vehicle. A matching filename, claim association, or similar appearance is not proof of vehicle identity. The paper mentions severity-related metadata, but the actual workbook, label vocabulary, and meaning of each value remain inaccessible and unaudited. No validated Minor/Moderate/Severe target is established here.

## Acquisition procedure

1. Read the official terms and complete the [CarDD permission form](https://cardd-ustc.github.io/docs/CarDD_license.pdf).
2. Send it to the authors and wait for written authorization.
3. Manually place the authorized archive under `datasets/raw/vehicle_damage/cardd/`; do not commit it.
4. Record the permission decision in `datasets/metadata/vehicle_damage_access.json` without copying personal contact details into the repository.
5. Inspect actual paths, license scope, and original split annotations. Keep original files immutable.
6. Convert train and validation only, then audit them. Leave the final test split unread until the experiment is frozen.

The small 80-image Kaggle dataset documented in [DATASET_GUIDE.md](../../DATASET_GUIDE.md) is not substituted for CarDD: its scale and label coverage are inadequate for the planned research claim.

## Independent source and license check (2026-12-23)

The official [CarDD project page](https://cardd-ustc.github.io/) still says to submit its licensing form before receiving the download link. The [license form](https://cardd-ustc.github.io/docs/CarDD_license.pdf) identifies PIC Lab at CAS as the owner, requires prior consent for scientific/statistical research, requires separate authorization for commercial use, prohibits redistribution without authorization, and asks publications to cite Wang et al., IEEE T-ITS 2023, DOI `10.1109/TITS.2023.3258480`. It is a permission agreement, not an open Creative Commons license. The form asks for affiliation, name, email, and signature and directs applicants to `wangxk0624@mail.ustc.edu.cn`.

The official source and paper do not publish an archive byte size. A third-party Hugging Face copy reports 3.06 GB, but that size is not an official CarDD archive measurement and the copy's platform metadata does not override the authors' terms. Do not use a mirror as a route around permission.

Two alternatives with an explicitly displayed CC BY 4.0 dataset license were checked. Their uploaders' rights and the provenance of individual images were not independently established; review those questions and the current dataset-version license before use.

| Candidate | Publicly reported extent / annotations | Class coverage | Fit and limits |
|---|---|---|---|
| [CAPSTONE Car Damage Detection (Roboflow)](https://universe.roboflow.com/capstone-nh0nc/car-damage-detection-t0g92) | Roboflow page reports 3,226 source images and exports YOLOv11 TXT/YAML or COCO boxes. Version 4 page lists 7,759 exported examples after three outputs per training example (6,800 train / 836 validation / 123 test), so those split counts are not unique source photographs. | Seven vehicle-part labels: Door, Light, Bonnet, Bumper, Dickey, Fender, Windshield; these identify parts and do not match CarDD's six damage-type labels. | Useful only as a separate part-localization experiment; resized to 256x256 with augmentation and split duplication concerns. Do not merge into CarDD classes. CC BY 4.0 is shown on the project page. |
| [car-damage-new v2 (Roboflow export on Hugging Face)](https://huggingface.co/datasets/JijoJS/car-damage-new1) | Dataset card reports 2,427 images and COCO annotations; image export is resized/stretched to 416x416. Archive byte size and actual split row counts were not established. | `Scratch-dLwl` (one scratch class in the export). | Potential scratch-only supplemental data, not a six-class baseline. The export card states CC BY 4.0; verify with the original [Roboflow project](https://universe.roboflow.com/jijo/car-damage-new) before use. |

The common Kaggle COCO car-damage dataset is described by secondary sources as 80 images, but an authoritative usable license was not verified in this review, so it is not recommended as an acquisition option. No alternative is a substitute for CarDD's six-class research benchmark without an explicit scope change.

## Permission request instructions

1. Download only the one-page form linked on the official project site. Read all restrictions before signing.
2. Fill in affiliation, applicant name, contact email, and signature. Ask the PI/department if the student should apply individually or through the institution.
3. Email the completed form to `wangxk0624@mail.ustc.edu.cn`. In the email, identify this as a final-year academic research project and request prior written permission and the archive link for research-only use.
4. Ask the authors to confirm scope explicitly: local train/validation use, whether the original test split may be retained unopened until final evaluation, whether trained weights/metrics/figures may be retained or included in a thesis, and any deletion/retention rules. Do not assume permission for redistribution or commercial use.
5. Wait for written approval and the official download link. Keep the reply and signed form outside version control; record only a non-sensitive authorization reference in the local manifest.
6. Download manually only after approval. Preserve the original archive, record its byte size and SHA-256, inspect only train/validation during development, and document the archive structure before conversion. Do not access the final test split.
