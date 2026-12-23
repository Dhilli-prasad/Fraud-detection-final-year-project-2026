# Step 10 — Vehicle damage detection and image comparison

## Status

**Data-independent software foundation: implemented. Data-dependent training and evaluation: blocked.**

CarDD is not present in the workspace. Its authors require prior written permission, and the archive layout and rights have not been verified locally. No dataset, pretrained weights, or other large files were downloaded. No model was trained, no predictions were generated, and no before/after pair or severity label was fabricated.

The local dataset audit found **0 train images and 0 validation images**. It did not inspect the final test split. See [the dataset audit JSON](reports/computer_vision/dataset_audit/dataset_audit.json).

## What is implemented

- `src/computer_vision/` contains image validation, safe claim-scoped evidence storage, dataset validation, COCO-to-YOLO conversion, optional damage-model inference, alignment, comparison, severity-unavailable responses, and a visual-claim service.
- The model loader will not download weights implicitly and rejects weights without matching damage-class metadata. If weights are absent, it returns `model_unavailable`, not a fabricated “no damage” result.
- Training and validation generate a YOLO data specification with **train and validation only**. Dataset fingerprints and routine audits likewise exclude test data. Test conversion requires explicit opt-in after settings are frozen.
- The converter preserves original COCO files and converts only bounding boxes. It does not interpret missing annotations as negative claims.
- The image-comparison service requires reliable geometric alignment before comparing boxes, marks vehicle identity and damage timing as unverified, and keeps all image findings separate from the tabular fraud probability.
- Severity is explicitly `severity_unavailable`; bounding-box area is reported only as a visual measurement.
- [The Colab notebook](notebooks/vehicle_damage_training.ipynb) is gated on written dataset permission and a working CUDA GPU. Its workflow converts and audits train/validation data, runs a smoke test, then trains and evaluates on validation only.
- Synthetic data is used only in software tests. It is not stored as research data and produces no reported model metrics.

## Verified dataset and hardware status

| Item | Observed result |
|---|---|
| Local processed vehicle-damage images | 0 train, 0 validation |
| Local vehicle-damage annotations | None available |
| Local damage-specific model weights | None |
| PyTorch / torchvision / Ultralytics in project `.venv` | Not installed |
| Local CUDA GPU | None detected; Intel Iris Xe only |
| RAM observation | 15.69 GB total; about 2.42 GB free at inspection |
| Dataset permission manifest | Pending; only the non-authorizing template exists |
| Final image test split | Not read or audited |

CarDD's published paper reports **4,000 images**, **more than 9,000 damage instances**, and six categories: dent, scratch, crack, glass shatter, lamp broken, and tire flat. It reports original splits of **2,816 train / 810 validation / 374 test**. These are source-reported figures, not a local audit. The original paper describes object boxes and segmentation annotations; the authorized archive itself remains uninspected.

## Files created or adapted

- `src/computer_vision/`: image handling, annotations, audit, inference, alignment, comparison, severity response, and training/evaluation helpers.
- `configs/vehicle_damage.yaml` and `datasets/processed/vehicle_damage/data.yaml`: proposed research configuration and class/split layout.
- `datasets/metadata/vehicle_damage_access.template.json` and `vehicle_damage_image_groups.template.csv`: blank permission and non-identifying grouping templates; neither grants access.
- `notebooks/vehicle_damage_training.ipynb`: guarded Colab workflow.
- `tests/test_vehicle_damage.py`: synthetic software tests.
- `reports/computer_vision/dataset_audit/dataset_audit.json`: actual local filesystem audit; it records no images and no test access.
- Research reports: `VEHICLE_DAMAGE_DATASET_REPORT.md`, `VEHICLE_DAMAGE_MODEL_REPORT.md`, `IMAGE_COMPARISON_REPORT.md`, and `COMPUTER_VISION_VALIDATION_REPORT.md`.
- `.gitignore`: preserves only safe scaffold/template files while ignoring downloaded data and model artifacts.

No existing tabular preprocessing, calibration, SHAP, or fraud-model artifacts were changed. No PyTorch/Ultralytics dependency was added to `requirements.txt`.

## Blockers before a genuine model result

1. Complete and send the official CarDD licensing form; wait for written authorization.
2. Manually acquire the authorized archive, retain the source files unchanged, and document the verified archive structure.
3. Populate the permission manifest only after authorization; add opaque vehicle/event groups if the source provides reliable group identifiers.
4. Convert and audit the official train/validation splits. Resolve corrupt images, incomplete annotations, duplicates, near-duplicates, and group leakage before training.
5. Run the Colab GPU smoke test, inspect the checkpoint and training logs, then train the experimental YOLO11n model.
6. Report actual validation metrics and images. Freeze weights and inference settings before any final-test evaluation.
7. Acquire verified same-vehicle image pairs and validated severity labels before claiming temporal comparison or severity classification.

## Reproducible Windows PowerShell commands

Run from the repository root. Activate the existing project environment first:

```powershell
.\.venv\Scripts\Activate.ps1
```

Audit only train and validation (currently expected to report `dataset_unavailable`):

```powershell
python -m src.computer_vision.dataset_validator
```

After authorization and manual archive inspection, convert one split at a time. Adjust paths to match the verified archive:

```powershell
python -m src.computer_vision.dataset_converter --annotations datasets/raw/vehicle_damage/cardd/annotations/instances_train.json --images datasets/raw/vehicle_damage/cardd/images/train --output datasets/processed/vehicle_damage --split train
python -m src.computer_vision.dataset_converter --annotations datasets/raw/vehicle_damage/cardd/annotations/instances_val.json --images datasets/raw/vehicle_damage/cardd/images/val --output datasets/processed/vehicle_damage --split val
python -m src.computer_vision.dataset_validator --dataset-root datasets/processed/vehicle_damage --group-manifest datasets/metadata/vehicle_damage_image_groups.csv
```

Training commands are provided for an authorized, CUDA-enabled Colab environment after the permission manifest is approved and data audit passes:

```powershell
python -m src.computer_vision.train_damage_model --smoke-test
python -m src.computer_vision.train_damage_model
python -m src.computer_vision.evaluate_damage_model --weights artifacts/computer_vision/damage_detection/best.pt
```

The current Windows machine has no CUDA GPU and should use the notebook rather than full local training. The commands above do not install packages; the Colab notebook contains the explicit optional dependency setup. Test data remains excluded from these commands.

## Completion checklist

- [x] Inspect the existing repository, Step 9 state, dataset guide, image profile, and annotation validator.
- [x] Confirm CarDD's author-permission requirement and separate source-reported statistics from local observations.
- [x] Do not download data or weights; do not install or upgrade packages.
- [x] Implement data-independent, test-split-safe software components and guarded Colab workflow.
- [x] Add synthetic tests for image safety, conversion, audit, model-unavailable responses, comparison, and test-split protection.
- [ ] Obtain dataset authorization and inspect the actual archive.
- [ ] Run a GPU smoke test and train an actual damage model.
- [ ] Produce actual held-out validation metrics, annotation samples, and model outputs.
- [ ] Validate same-vehicle pairing and severity labels.
- [ ] Consider final test evaluation only after model and inference settings are frozen.

**Step 10's software foundation is ready for authorized data. Step 10 is not a trained or validated damage-detection result.**

## Follow-up readiness review (2026-12-23)

- **Local hardware:** Intel Core i5-1235U, 15.69 GiB RAM (2.60 GiB available at inspection), Intel Iris Xe integrated graphics, no NVIDIA driver/tooling, no CUDA GPU, and 70.2 GiB free project-volume space. Project environment: Python 3.12.10; PyTorch and Ultralytics are not installed. Local YOLO training is impractical; use Colab GPU.
- **CarDD access:** the official page requires a completed licensing form and the authors' prior consent. The license permits scientific/statistical research only after consent, separately authorizes commercial use, and forbids redistribution absent permission. No official archive byte size is published; no download was attempted. See `VEHICLE_DAMAGE_DATASET_REPORT.md` for verified alternatives and the exact request steps.
- **Implementation review:** existing converter, train/validation-only validator and fingerprint helpers, image safety, model-gated detector, alignment/comparison, and visual-only claim service are retained. Existing train/evaluate helpers support YOLO11n transfer learning, configured training-only augmentations, checkpoint saving, and validation-only metrics. There are no real-data or GPU inference results yet.
- **Notebook:** existing CUDA/permission-gated Colab notebook remains the training path. Its initial batch is now selected from visible GPU VRAM (4/8/16) instead of always assuming 8. It still requires manual placement of an authorized dataset and manual confirmation of archive paths.
- **Repository protection:** no `.git` directory was found in the project or its ancestor path, and no enclosing Git repository was detected. `.gitignore` already excludes environments, secrets, datasets, and artifacts; explicit checkpoint formats, notebook/temp caches, and private evidence paths were added.
- **Validation:** focused Step 10 tests passed (see current test result in `PROJECT_STATUS.md`). No model training, dataset download, or final-test image access occurred.

No real annotation quality can be confirmed until authorized files are supplied. The comparison code can compare visible detections only after a trained model exists; feature-based alignment does not verify vehicle identity or event timing. Before/after pairs and validated severity labels remain absent.
