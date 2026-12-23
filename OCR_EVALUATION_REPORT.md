# Step 11 evaluation report

**Status:** implementation tests only; model evaluation has not been performed.

The current workspace contains no authorized plate dataset, plate-specific detector weights, EasyOCR weights, or ground-truth registration labels. Therefore detection and OCR performance, accuracy, error rates, and real-world behavior are **not measured**. No sample outputs or metrics are claimed.

The software test suite uses synthetic image fixtures and fake model/reader interfaces only to test validation, service states, format rules, manual crops, and metric calculations. These tests do not measure OCR or detection quality. `src/ocr/evaluate_ocr.py` accepts labeled ground-truth/prediction pairs and optional measured latency; it cannot generate predictions or labels.

For the eventual approved experiment, freeze a permissioned, group-separated validation set and report detection precision/recall/mAP and OCR exact match/CER/unreadable rate separately. Document model/data versions, split provenance, hardware, confidence thresholds, and manual review rates. Test data must remain sealed until the approved final evaluation.
