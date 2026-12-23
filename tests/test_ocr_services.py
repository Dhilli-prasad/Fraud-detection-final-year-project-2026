from __future__ import annotations

import io

import numpy as np
from PIL import Image

from src.ocr.evaluate_ocr import evaluate_ocr_pairs
from src.ocr.ocr_service import OcrService
from src.ocr.manual_verification import ManualRegistrationVerification
from src.ocr.plate_detector import PlateDetector
from src.ocr.registration_matcher import RegistrationConsistencyService
from src.ocr.registration_reader import RegistrationReader
from src.ocr.registration_validator import validate_indian_registration


def image_bytes() -> bytes:
    output = io.BytesIO()
    Image.fromarray(np.full((360, 640, 3), 170, dtype=np.uint8)).save(output, format="PNG")
    return output.getvalue()


def test_indian_formats_and_rejections():
    assert validate_indian_registration("KA 03 MK 1234")["status"] == "supported_format"
    assert validate_indian_registration("22BH1234AB")["status"] == "supported_format"
    assert validate_indian_registration("22BH0000AB")["status"] == "unsupported_format"
    assert validate_indian_registration("ZZ 03 MK 1234")["status"] == "unsupported_format"


def test_normalizer_keeps_corrections_as_alternatives():
    from src.ocr.registration_normalizer import normalize_registration

    result = normalize_registration("ka 03 mo 1234")
    assert result["normalized"] == "KA03MO1234"
    assert result["alternatives"]
    assert result["automatic_correction_applied"] is False


def test_missing_local_ocr_weights_is_explicit(tmp_path):
    service = OcrService(tmp_path)
    result = service.recognize(np.zeros((100, 300, 3), dtype=np.uint8))
    assert result["status"] == "model_unavailable"
    assert service.model_version is None


def test_manual_crop_image_is_validated_and_forwarded(tmp_path):
    class FakeOcr:
        def recognize(self, crop, **kwargs):
            assert crop.shape == (360, 640, 3)
            return {"status": "ok", "normalized": "KA03MK1234", "confidence": 0.9}

        @property
        def model_version(self):
            return "fake"

    reader = RegistrationReader(PlateDetector(tmp_path / "missing.pt"), FakeOcr())
    result = reader.read(manual_crop=image_bytes(), filename="crop.png")
    assert result["status"] == "ok"
    assert result["detection_source"] == "manual_crop"


def test_entered_number_alone_does_not_claim_consistency():
    service = RegistrationConsistencyService(RegistrationReader(PlateDetector("missing.pt"), OcrService("missing")))
    result = service.assess("claim", "KA03MK1234", None, None)
    assert result["status"] == "insufficient_information"
    assert result["fraud_conclusion"] is None


def test_entered_number_with_invisible_plate_is_not_consistent():
    class NoPlateReader:
        def read(self, *args, **kwargs):
            return {"status": "plate_not_visible", "confidence": 0.0, "normalized": ""}

    service = RegistrationConsistencyService(NoPlateReader())
    result = service.assess("claim", "KA03MK1234", b"before", None)
    assert result["status"] == "plate_not_visible"


def test_ocr_metrics_use_labeled_pairs_only():
    result = evaluate_ocr_pairs([("KA03MK1234", "KA03MK1234"), ("KA03MK1234", None)], [0.2, 0.4])
    assert result["sample_count"] == 2
    assert result["exact_match_accuracy"] == 0.5
    assert result["unreadable_rate"] == 0.5
    assert abs(result["mean_latency_seconds"] - 0.3) < 1e-12


def test_manual_verification_does_not_suppress_unsupported_format_review():
    result = ManualRegistrationVerification.verify(entered_text="not a plate", verification_source="reviewer")
    assert result["requires_human_review"] is True
    assert result["automated_ocr_succeeded"] is False
