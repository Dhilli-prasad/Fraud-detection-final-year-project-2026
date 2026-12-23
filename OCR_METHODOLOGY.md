# Step 11 OCR and registration methodology

## Intended pipeline

1. Validate the uploaded image using the existing image validation limits and warnings.
2. Run an explicitly configured, local, plate-specific YOLO checkpoint. The standard `yolo11n.pt` COCO model is not a plate detector and is not accepted as one. The service verifies checkpoint metadata and class name and does not fetch weights.
3. Preserve all plate candidates. Multiple detections return a review state instead of selecting a plate automatically.
4. Crop the plate and apply a selectable preprocessing method (original, gray, CLAHE, denoise, adaptive threshold, deskew, or provided-corner perspective rectification). No OCR model or image-processing step is treated as evidence of vehicle identity.
5. Run local English EasyOCR with downloads disabled. Normalize only case, whitespace, and hyphens. Character confusions are exposed as alternatives; no character is silently corrected.
6. Apply format-only checks to selected standard Indian and Bharat Series syntax. This does not verify registration issuance, ownership, current status, or RTO records. Nonstandard/temporary/export/legacy cases may be unsupported.
7. Compare entered, before-image, and after-image strings only when observations exist. Return potential mismatch/low-confidence/unsupported states for human review; never infer fraud.
8. Preserve a manual-verification record with original model output, chosen value, reviewer, timestamp, and correction where applicable. Evidence retention remains opt-in and uses the existing private evidence mechanism.

## Format scope

The configured Bharat Series pattern follows the 2021 rule's basic shape: two year digits, `BH`, four digits, and one or two letters excluding I/O. The standard pattern is a deliberately limited syntax allowlist, not an authoritative enumeration of every historical/current registration class. Sources: [G.S.R. 594(E), 26 Aug 2021](https://upload.indiacode.nic.in/showfile?actid=AC_CEN_30_42_00009_198859_1517807326286&filename=20th_gsr_594%28e%29_26_.08.2021_bh_series_registration_mark_rules.pdf&type=notification), [CMVR 1989, rule 50](https://upload.indiacode.nic.in/showfile?actid=AC_CEN_30_42_00009_198859_1517807326286&filename=Cmvr1989.pdf&type=rule#page=41), and [Motor Vehicles Act section 41](https://www.indiacode.nic.in/bitstream/123456789/1798/1/aA1988-59.pdf#page=31). Plate layout may span two lines; current parsing is OCR-line ordering plus normalized concatenation and needs authorized labeled evaluation.

## Evaluation protocol

Use a permissioned held-out validation split with ground-truth plate boxes and exact registration strings. Group split by vehicle/source to prevent near-duplicate leakage. Report detection precision, recall, mAP50 and mAP50-95 separately from OCR exact-match accuracy, character error rate, unreadable rate, confidence calibration/coverage, and latency. Report results by plate layout, image quality, lighting, and occlusion when labels support it. The helper `evaluate_ocr_pairs` computes only exact-match accuracy, character error rate, unreadable rate, and supplied inference latency. No dataset or ground-truth labels are currently present, so no model performance result is available.

## Local optional runtime

The workspace currently lacks EasyOCR, Torch, TorchVision, and Ultralytics. The optional `requirements-ocr-cpu.txt` records a Windows/Python 3.12 CPU-oriented profile; installing Torch/TorchVision is a substantial download (the reviewed Torch wheel is about 126.7 MB; EasyOCR wheel about 2.9 MB; its standard CRAFT and English recognition model assets total roughly 98 MB). These are approximate source-reported package/asset sizes and vary by platform/version. No packages or assets were fetched. Use the official [PyTorch selector](https://docs.pytorch.org/get-started/locally/) and [EasyOCR installation guidance](https://pypi.org/project/easyocr/) to choose current compatible builds. EasyOCR supports CPU inference and a `download_enabled=False` mode; this project requires local model files to prevent hidden downloads.

## Risks and limits

- No plate detector checkpoint, OCR weights, authorized dataset, or labeled validation set exists in this workspace.
- OCR can be wrong even at high confidence. Confidence thresholds are review routing controls, not probabilities of correctness.
- Number-plate syntax and OCR agreement cannot establish vehicle identity, ownership, accident timing, causation, claim truth, or fraud.
- Images can contain personal information. Keep private evidence outside version control and retain only under an approved policy.
- Registration findings remain separate from frozen tabular fraud probability and cannot trigger automatic claim rejection.
