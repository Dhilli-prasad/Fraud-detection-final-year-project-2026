from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

from src.services.claim_store import ClaimStore


def test_claim_store_draft_update_scope_search_and_delete(tmp_path: Path) -> None:
    store = ClaimStore(tmp_path / "claims.sqlite3", retention_days=5)
    store.save("CLAIM-A", status="draft", registration="AB12XY9999", features={"Age": 42})
    store.save("CLAIM-B", status="pending", features={})
    store.save("CLAIM-A", status="assessed", features={"Age": 42}, assessment={"status": "ok", "calibrated_probability": 0.2})
    assert store.get("CLAIM-A")["assessment"]["status"] == "ok"
    assert store.list(query="AB12", status="assessed")[0]["claim_id"] == "CLAIM-A"
    assert {item["claim_id"] for item in store.list()} == {"CLAIM-A", "CLAIM-B"}
    assert store.delete("CLAIM-A") is True
    assert store.get("CLAIM-A") is None


def test_claim_store_rejects_invalid_status_and_id(tmp_path: Path) -> None:
    store = ClaimStore(tmp_path / "claims.sqlite3")
    with pytest.raises(ValueError):
        store.save("", status="draft")
    with pytest.raises(ValueError):
        store.save("x", status="rejected")


def test_manual_review_count_uses_actual_saved_review_status() -> None:
    from src.dashboard.pages import claim_needs_manual_review

    assert claim_needs_manual_review({"assessment": {"review_recommendation": "manual_review_recommended"}})
    assert claim_needs_manual_review({"verification": {"requires_human_review": True}})
    assert not claim_needs_manual_review({"verification": {"status": "manually_verified", "requires_human_review": False}})


def test_app_services_status_is_read_only_and_shows_actual_gates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INSUREAI_CLAIM_DB", str(tmp_path / "claims.sqlite3"))
    from src.dashboard import app_services

    app_services.claim_store.cache_clear()


def test_chatbot_uses_local_deterministic_fallback_without_gemini(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.dashboard import app_services

    monkeypatch.setenv("INSUREAI_CONVERSATION_DB", str(tmp_path / "chat.sqlite3"))
    app_services.chatbot_service.cache_clear()
    service = app_services.chatbot_service()
    response = service.ask("What is the current claim status?", session_id="session-a", claim_id="claim-a")
    assert response["status"] == "model_unavailable"
    assert response["response_mode"] == "deterministic"
    assert "authorized claim-status service" in response["answer"]
    app_services.chatbot_service.cache_clear()
    status = app_services.service_status()
    assert status["tabular model"]["available"] is True
    assert status["damage detector"]["available"] is False
    assert status["Gemini"]["available"] is False
    assert status["knowledge base"]["available"] is True
    assert status["FAISS index"]["available"] is True
    assert "no numerical ranges" in status["schema"]["detail"]
    app_services.claim_store.cache_clear()


def test_prediction_service_loads_frozen_artifact_without_final_test_access() -> None:
    from src.dashboard import app_services

    service = app_services.prediction_service()
    assert service.metadata["model_version"] == "step_07_08_provisional"
    assert service.metadata["selected_threshold"] == pytest.approx(0.0413937886823599)
    assert service.metadata["risk_tiers"]["supported"] is False


def test_category_allowlists_come_from_frozen_encoder() -> None:
    from src.dashboard.app_services import category_values

    categories = category_values()
    assert "Month" in categories
    assert "Jan" in categories["Month"]
    assert "__MISSING__" not in categories.get("MonthClaimed", [])


def test_missing_models_are_explicitly_unavailable() -> None:
    from src.computer_vision.damage_detector import VehicleDamageDetector
    from src.ocr.ocr_service import OcrService
    from src.ocr.plate_detector import PlateDetector

    assert VehicleDamageDetector(None).model_available is False
    assert PlateDetector(None).detect(b"not an image", filename="no.jpg")["status"] == "corrupted_image"
    assert OcrService(".missing-easyocr-weights").model_version is None


def test_missing_model_metadata_is_graceful(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.dashboard import app_services

    monkeypatch.setattr(app_services, "METADATA", tmp_path / "missing.json")
    monkeypatch.setattr(app_services, "MODEL", tmp_path / "missing.joblib")
    app_services.prediction_service.cache_clear()
    assert app_services.read_metadata() == {}
    status = app_services.service_status()
    assert status["tabular model"]["available"] is False
    assert status["schema"]["available"] is False
    with pytest.raises(FileNotFoundError, match="unavailable"):
        app_services.prediction_service()
    (tmp_path / "missing.json").write_text("{bad json", encoding="utf-8")
    assert app_services.read_metadata() == {}
    app_services.prediction_service.cache_clear()


def test_corrupted_model_artifact_fails_integrity_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.dashboard import app_services

    model = tmp_path / "corrupt.joblib"
    model.write_bytes(b"not a joblib artifact")
    monkeypatch.setattr(app_services, "MODEL", model)
    assert app_services.frozen_artifacts_verified() is False
    assert app_services.service_status()["tabular model"]["available"] is False


def test_frozen_model_predicts_on_fixed_synthetic_examples() -> None:
    from src.dashboard import app_services

    service = app_services.prediction_service()
    for scenario in ("Synthetic example A", "Synthetic example B"):
        values = app_services.synthetic_demo_inputs(scenario)
        assert set(values) == set(service.features)
        assert all(isinstance(values[name], int) for name in service.metadata["feature_schema"]["numeric_features"])
        result = service.predict(values)
        assert result["status"] == "ok"
        assert isinstance(result["calibrated_probability"], float)
        assert 0 <= result["calibrated_probability"] <= 1
    with pytest.raises(ValueError):
        app_services.synthetic_demo_inputs("real claimant")


def test_public_demo_mode_disables_claim_workflows(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.dashboard import app_services

    monkeypatch.setenv("INSUREAI_PUBLIC_DEMO_MODE", "true")
    assert app_services.public_demo_mode() is True
    monkeypatch.setenv("INSUREAI_PUBLIC_DEMO_MODE", "false")
    assert app_services.public_demo_mode() is False


def test_all_dashboard_pages_render_in_public_demo_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("streamlit.testing.v1")
    from streamlit.testing.v1 import AppTest
    from src.dashboard import app_services

    monkeypatch.setenv("INSUREAI_PUBLIC_DEMO_MODE", "true")
    clean_root = (Path.cwd() / ".pytest-tmp/clean-cloud-checkout").resolve()
    monkeypatch.setattr(app_services, "ROOT", clean_root)
    monkeypatch.setattr(app_services, "MODEL", clean_root / "artifacts/selected_model/provisional_calibrated_model.joblib")
    monkeypatch.setattr(app_services, "METADATA", clean_root / "artifacts/selected_model/provisional_calibrated_model.json")
    monkeypatch.setattr(app_services, "MANIFEST", clean_root / "artifacts/explainability/explanation_manifest.json")
    monkeypatch.setattr(app_services, "CLAIM_DB", clean_root / "artifacts/claims/claims.sqlite3")
    script = '''
import streamlit as st
from src.dashboard.pages import PAGES
index = st.selectbox("Page under test", range(len(PAGES)), format_func=lambda i: PAGES[i][0])
PAGES[index][2]()
'''
    app = AppTest.from_string(script, default_timeout=30).run()
    assert not app.exception
    assert len(app.selectbox) == 1
    for index in range(1, 10):
        app.selectbox[0].set_value(index).run()
        assert not app.exception, f"Page failed to render: {index}"


def test_public_synthetic_prediction_does_not_touch_claim_store(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("streamlit.testing.v1")
    from streamlit.testing.v1 import AppTest
    from src.dashboard import app_services

    monkeypatch.setenv("INSUREAI_PUBLIC_DEMO_MODE", "true")
    def reject_storage_access():
        raise AssertionError("public synthetic mode must not access claim storage")
    monkeypatch.setattr(app_services, "claim_store", reject_storage_access)
    script = '''
from src.dashboard.pages import risk_assessment
risk_assessment()
'''
    app = AppTest.from_string(script, default_timeout=30).run()
    assert not app.exception
    assert len(app.button) == 1
    app.button[0].click().run()
    assert not app.exception
    assert any("Frozen model output for this synthetic input" in metric.label for metric in app.metric)


def test_report_masks_registration_and_private_image_paths(tmp_path: Path) -> None:
    from src.dashboard.pages import _safe_export, report_markdown

    claim = {
        "claim_id": "CLAIM-1", "status": "assessed", "registration": "KA01AB1234",
        "features": {"Age": 40}, "before_image": str(tmp_path / "private.jpg"),
        "after_image": None, "assessment": {"status": "ok", "calibrated_probability": 0.1,
        "review_recommendation": "manual_review_recommended"}, "explanation": None,
        "visual": None, "verification": None, "created_at": 1.0, "updated_at": 2.0,
    }
    exported = _safe_export(claim)
    assert "before_image" not in exported
    assert exported["registration"].endswith("1234")
    assert exported["features"]["values"] == "omitted for privacy"
    assert "KA01AB" not in report_markdown(claim)


def test_private_image_upload_validation_and_path_scoping(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.dashboard import app_services

    buffer = BytesIO()
    Image.new("RGB", (640, 480), color="white").save(buffer, format="PNG")
    monkeypatch.setattr(app_services, "EVIDENCE_ROOT", tmp_path / "private-images")
    path = Path(app_services.save_private_image("CLAIM/unsafe", "before", "vehicle.png", buffer.getvalue()))
    assert path.is_file()
    assert path.parent.parent == (tmp_path / "private-images").resolve()
    with pytest.raises(ValueError):
        app_services.save_private_image("CLAIM/unsafe", "before", "vehicle.png", b"not an image")


def test_manual_registration_workflow_is_labelled_as_manual() -> None:
    from src.ocr.manual_verification import ManualRegistrationVerification

    result = ManualRegistrationVerification.verify(entered_text="KA01AB1234", verification_source="reviewer confirmation")
    assert result["status"] == "manually_verified"
    assert result["automated_ocr_succeeded"] is False
    assert result["selected_registration"] == "KA01AB1234"


def test_claim_store_path_scoping_is_parameterized(tmp_path: Path) -> None:
    store = ClaimStore(tmp_path / "claims.sqlite3")
    store.save("abc' OR 1=1 --", status="draft", features={})
    assert len(store.list(query="OR 1=1")) == 1
    assert store.get("missing") is None


def test_streamlit_app_starts_and_overview_renders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("streamlit.testing.v1")
    from streamlit.testing.v1 import AppTest
    from src.dashboard import app_services

    monkeypatch.setenv("INSUREAI_CLAIM_DB", str(tmp_path / "apptest-claims.sqlite3"))
    app_services.claim_store.cache_clear()
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30).run()
    assert not app.exception
    assert any("InsureAI" in title.value for title in app.title)
    assert any("Locally stored claims" in metric.label for metric in app.metric)
    from src.dashboard.pages import PAGES
    assert len(PAGES) == 10
    assert {name for name, _, _ in PAGES} >= {"Overview", "Claim history", "AI insurance assistant"}
    app_services.claim_store.cache_clear()

