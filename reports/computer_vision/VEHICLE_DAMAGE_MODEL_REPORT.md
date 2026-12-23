# Vehicle-damage model report

## Experimental status

**No model has been trained or evaluated.** The workspace has no CarDD images/annotations, no written permission manifest, no trained weights, and no local PyTorch/Ultralytics installation. The local dataset audit reports zero train and validation images. Training duration, precision, recall, mAP, confusion matrices, and actual detections are therefore **not available**. No value is estimated or fabricated.

The generic `yolo11n.pt` COCO checkpoint is not a damage detector. The inference service requires both a local checkpoint and metadata declaring the exact six damage classes; absent or mismatched model files return `model_unavailable`. It does not download weights implicitly.

## Predeclared software baseline

When authorized data and a GPU are available, the current configuration proposes:

| Setting | Configured value |
|---|---|
| Detector | Ultralytics YOLO11n, initialized from the published generic checkpoint |
| Image size | 640 pixels |
| Epochs | 50 |
| Batch | 8 |
| Seed | 42 |
| Early stopping patience | 10 |
| Horizontal flip | 0.5 |
| Rotation / translate / scale | 5 degrees / 0.1 / 0.3 |
| Mosaic | 0.5, disabled for final 10 epochs |
| HSV hue / saturation / value | 0.015 / 0.4 / 0.25 |
| MixUp, vertical flip, perspective, shear | Disabled |
| Validation | Original, unresampled validation images; augmentation disabled |

These are documented baseline settings, not tuned values or validated optimums. Actual archive labels may reveal that a setting is unsuitable; any change must be recorded before final-test evaluation. The smoke-test preset uses one epoch, batch two, and a 2% training fraction. A successful smoke test must produce a checkpoint before full training proceeds.

The training API checks the author-permission manifest, audits train/validation, and generates a temporary data specification containing only `images/train` and `images/val`. Its dataset fingerprint likewise reads only train and validation. Full local CPU training is disabled by default; the current machine has no CUDA GPU and limited free RAM at inspection, so the documented Colab GPU notebook is the practical route.

## Hardware readiness check (2026-12-23)

Observed in the existing Python 3.12.10 project environment: Intel Core i5-1235U (12th Gen, 10 cores / 12 logical processors), 15.69 GiB physical RAM with 2.60 GiB available during inspection, and 70.2 GiB free on the E: project volume. The prior local hardware audit found Intel Iris Xe integrated graphics and no CUDA GPU. `nvidia-smi` is unavailable and the NVIDIA driver service is absent. No dedicated GPU VRAM exists to report; integrated graphics shares system memory. PyTorch and Ultralytics are not installed, so `torch.cuda.is_available()` cannot be queried locally; CUDA training is unavailable in this environment. The current project environment is `.venv\Scripts\python.exe`, Python 3.12.10, 64-bit Windows.

Local CPU training is not recommended: the training helper requires an explicit CPU opt-in and the machine currently has only about 2.6 GiB free RAM, while the project has no installed training stack. Use a CUDA-enabled Colab runtime. The notebook pins Ultralytics `8.4.254`, which PyPI lists as a release on 2026-12-22; the library is AGPL-3.0 by default. The notebook now chooses an initial batch of 4 / 8 / 16 from reported GPU VRAM (<12 / 12–<20 / ≥20 GiB). These are starting values; smoke-test and observe memory before the full run.

## Evaluation plan

After training, evaluate the unchanged validation split and report Ultralytics' actual box precision, recall, mAP@0.5, mAP@0.5:0.95, class-wise metrics where available, timing, and saved plots/confusion matrices. Preserve the final test split until model weights, confidence threshold, image size, and comparison rules are frozen. Validation metrics do not establish production readiness or performance on modern Indian insurance claims.

## Licensing and interpretation

Ultralytics' YOLO package is distributed under AGPL-3.0 by default, with separate commercial licensing options; check the current [Ultralytics licensing information](https://www.ultralytics.com/license) before distribution or product use. This report does not provide legal advice.

Damage detections and confidence scores are visual-model outputs, not calibrated fraud probabilities. Detection quality depends on image quality, domain, annotation quality, and category frequency. A damage detection does not prove that damage is claim-related, occurred at a particular time, or indicates fraud. A missing detection does not prove that a vehicle is undamaged.
