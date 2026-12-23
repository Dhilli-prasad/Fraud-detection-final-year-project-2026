# Computer-vision software validation report

## Environment observations

- Windows, Python 3.12.10, project `.venv`.
- Streamlit 1.69.0, Pillow 13.0.0, OpenCV-headless 4.14.0.94, PyYAML 6.0.5, pytest 9.2.0.
- PyTorch, torchvision, and Ultralytics are not installed.
- Hardware inspection found Intel Iris Xe integrated graphics and no CUDA GPU. A follow-up check on 2026-12-23 observed 2.60 GiB available of 15.69 GiB RAM, an Intel Core i5-1235U, and 70.2 GiB free on the project volume. No NVIDIA driver/tool was found. PyTorch and Ultralytics are absent from the project environment.
- No package was installed or upgraded. A dependency-resolution dry run was stopped; it was not an installation.

## Dataset audit

The actual command `python -m src.computer_vision.dataset_validator` reported:

```text
Dataset status: dataset_unavailable
Images audited: 0
Test split audited: False
```

This is the observed local result, not a claim about CarDD. The final image test split was not opened. No image visualizations were generated because no train/validation images exist.

## Software tests

The focused command `.\.venv\Scripts\python.exe -m pytest -q tests\test_vehicle_damage.py` previously completed with **23 passed, 0 failed**. The full current repository suite completed with **93 passed, 0 failed** using `.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --basetemp .pytest-tmp`. The synthetic fixtures exercise image validation and path safety, evidence retention, COCO conversion, test-split guards, duplicate/group audits, training/validation-only data specifications and fingerprints, absent-model handling, comparison safeguards, and severity-unavailable output. The notebook JSON and Python code cells also parsed successfully after adding a GPU-VRAM-based initial batch choice.

Full repository test results are recorded in the Step 10 handoff after the full suite is run. No model-training, model-inference, dataset-quality, or visual-comparison test has been claimed.

## Reproduction

From the repository root with the existing environment:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pytest -q tests\test_vehicle_damage.py
python -m src.computer_vision.dataset_validator
```

Training and validation remain blocked until CarDD permission and data are present and require Colab GPU according to the supplied notebook. The notebook's package installation cell is explicit and applies to its Colab runtime only; no local environment upgrade is performed by these tests. No download, model training, model inference, or final-test split access occurred in this review.
