"""Lazy application service factories; importing this module loads no models."""

from __future__ import annotations

import json
import hashlib
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

from src.chatbot.chatbot_service import ChatbotService
from src.chatbot.claim_information_collector import ClaimInformationCollector
from src.chatbot.conversation_manager import ConversationManager
from src.chatbot.gemini_client import GeminiClient
from src.chatbot.response_generator import ResponseGenerator
from src.computer_vision.damage_comparator import VehicleDamageComparator
from src.computer_vision.damage_detector import VehicleDamageDetector
from src.computer_vision.visual_claim_service import VisualClaimAssessmentService
from src.decision.prediction_service import ClaimPredictionService
from src.explainability.calibrated_explainer import (
    CalibratedProbabilityPredictor,
    build_calibrated_explainer,
)
from src.explainability.explanation_service import ClaimExplanationService
from src.ocr.manual_verification import ManualRegistrationVerification
from src.ocr.ocr_service import OcrService
from src.ocr.plate_detector import PlateDetector
from src.ocr.registration_matcher import RegistrationConsistencyService
from src.ocr.registration_reader import RegistrationReader
from src.rag.document_registry import DocumentRegistry
from src.rag.embedding_service import EmbeddingService
from src.rag.rag_pipeline import RagPipeline
from src.rag.retriever import Retriever
from src.rag.vector_store import FaissVectorStore
from src.services.claim_store import ClaimStore

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "artifacts/selected_model/provisional_calibrated_model.joblib"
METADATA = ROOT / "artifacts/selected_model/provisional_calibrated_model.json"
MANIFEST = ROOT / "artifacts/explainability/explanation_manifest.json"
FREEZE = ROOT / "FINAL_EVALUATION_FREEZE.json"
CLAIM_DB = ROOT / "artifacts/claims/claims.sqlite3"
EVIDENCE_ROOT = ROOT / "private_claim_images"


class _LazyService:
    """Small proxy that resolves an existing cached service only on first use."""

    def __init__(self, factory):
        self._factory = factory
        self._service = None

    def __getattr__(self, name):
        if self._service is None:
            self._service = self._factory()
        return getattr(self._service, name)


def read_metadata() -> dict[str, Any]:
    """Return frozen metadata when deployed; missing files mean unavailable."""
    try:
        value = json.loads(METADATA.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def public_demo_mode() -> bool:
    """Fail closed when deployment explicitly enables the public demo profile."""
    value = os.getenv("INSUREAI_PUBLIC_DEMO_MODE")
    if value is None:
        try:
            import streamlit as st

            value = st.secrets.get("INSUREAI_PUBLIC_DEMO_MODE", "false")
        except Exception:
            value = "false"
    return str(value).casefold() in {"1", "true", "yes"}


def frozen_artifacts_verified() -> bool:
    """Check selected model and metadata hashes without deserializing weights."""
    try:
        freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
        expected = freeze["sha256"]
        if freeze.get("freeze_status") != "frozen_before_holdout_access":
            return False
        for path, key in ((MODEL, "model"), (METADATA, "metadata")):
            if not path.is_file() or not expected.get(key):
                return False
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest().casefold() != str(expected[key]).casefold():
                return False
    except (OSError, UnicodeError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return False
    return True


@lru_cache(maxsize=1)
def claim_store() -> ClaimStore:
    days = int(os.getenv("INSUREAI_CLAIM_RETENTION_DAYS", "365"))
    path = Path(os.getenv("INSUREAI_CLAIM_DB", str(CLAIM_DB)))
    if not path.is_absolute():
        path = ROOT / path
    return ClaimStore(path, retention_days=days)


@lru_cache(maxsize=1)
def prediction_service() -> ClaimPredictionService:
    if not frozen_artifacts_verified():
        raise FileNotFoundError("Frozen tabular model or metadata is unavailable or failed its integrity check")
    metadata = read_metadata()
    if not metadata.get("feature_schema"):
        raise FileNotFoundError("Frozen model metadata or feature schema is unavailable")
    return ClaimPredictionService(MODEL, metadata)


@lru_cache(maxsize=1)
def category_values() -> dict[str, list[str]]:
    """Read categorical allowlists from the frozen fitted OneHotEncoder."""
    prediction = prediction_service()
    try:
        frozen = prediction.model.calibrated_classifiers_[0].estimator
        pipeline = frozen.estimator
        categorical = pipeline.named_steps["preprocessing"].named_steps["preprocessor"].named_transformers_["categorical"]
        encoder = categorical.named_steps["one_hot"]
        return {
            feature: [str(value) for value in values if str(value) != "__MISSING__"]
            for feature, values in zip(prediction.metadata["feature_schema"]["categorical_features"], encoder.categories_, strict=True)
        }
    except (AttributeError, KeyError, IndexError, TypeError):
        return {}


def synthetic_demo_inputs(scenario: str) -> dict[str, Any]:
    """Build a clearly synthetic input from the frozen schema and encoder."""
    if scenario not in {"Synthetic example A", "Synthetic example B"}:
        raise ValueError("Choose one of the predefined synthetic examples")
    prediction = prediction_service()
    schema = prediction.metadata["feature_schema"]
    numeric = set(schema["numeric_features"])
    categorical = set(schema["categorical_features"])
    categories = category_values()
    use_last = scenario.endswith("B")
    values: dict[str, Any] = {}
    for feature in schema["input_features"]:
        if feature in numeric:
            # No model-declared numeric bounds exist. These are placeholders,
            # not typical, valid, or representative insurance claim values.
            values[feature] = 1 if use_last else 0
        elif feature in categorical and categories.get(feature):
            choices = categories[feature]
            values[feature] = choices[-1] if use_last else choices[0]
        else:
            raise RuntimeError(f"The frozen encoder has no synthetic demo value for {feature}")
    return values


@lru_cache(maxsize=1)
def explanation_service() -> ClaimExplanationService:
    prediction = prediction_service()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    training = ROOT / "datasets/processed/insurance_claims/splits/development/train.csv"
    if manifest.get("final_test_accessed") is not False or not training.is_file():
        raise RuntimeError("Approved development-only SHAP background is unavailable")
    rows = manifest.get("background_rows", [])
    if not rows:
        raise RuntimeError("Validated Step 9 background row IDs are missing")
    frame = pd.read_csv(training, nrows=max(rows) + 1)
    background = frame.iloc[rows].loc[:, prediction.features].copy()
    predictor = CalibratedProbabilityPredictor(
        prediction.model,
        prediction.features,
        read_metadata()["feature_schema"]["numeric_features"],
    )
    explainer = build_calibrated_explainer(predictor, background, seed=42)
    return ClaimExplanationService(prediction, explainer, permutation_repeats=2)


@lru_cache(maxsize=1)
def visual_service() -> VisualClaimAssessmentService:
    detector = VehicleDamageDetector(None)
    comparator = VehicleDamageComparator(detector)
    plate_detector = PlateDetector(None)
    ocr = OcrService(ROOT / "artifacts/ocr/easyocr")
    reader = RegistrationReader(plate_detector, ocr)
    return VisualClaimAssessmentService(
        comparator,
        registration_service=RegistrationConsistencyService(reader),
    )


@lru_cache(maxsize=1)
def chatbot_service() -> ChatbotService:
    metadata = read_metadata()
    if not metadata.get("feature_schema"):
        # Chatbot itself is optional; claim collection is not safe without the frozen schema.
        raise RuntimeError("Chatbot claim schema is unavailable with model metadata")
    conversation_path = Path(os.getenv("INSUREAI_CONVERSATION_DB", str(ROOT / "artifacts/chatbot/conversations.sqlite3")))
    if not conversation_path.is_absolute():
        conversation_path = ROOT / conversation_path
    conversations = ConversationManager(
        conversation_path,
        max_history_messages=12,
        retention_days=30,
    )
    # Step 13.6 bounds live evaluation and app calls to one request per prompt.
    generator = ResponseGenerator(GeminiClient(max_retries=0))
    return ChatbotService(
        conversation_manager=conversations,
        rag_pipeline=_LazyService(methodology_rag_pipeline),
        response_generator=generator,
        prediction_service=_LazyService(prediction_service),
        explanation_service=_LazyService(explanation_service),
        visual_service=_LazyService(visual_service),
        claim_collector=ClaimInformationCollector(feature_schema=metadata["feature_schema"]),
        persist_claim_information=False,
    )


@lru_cache(maxsize=1)
def methodology_rag_pipeline() -> RagPipeline:
    """Load only the evaluated project-authored methodology index."""
    config_path = ROOT / "configs/rag.yaml"
    try:
        import yaml

        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        registry = DocumentRegistry(ROOT / config["documents"]["registry"])
        sources = {entry["source_id"]: entry for entry in registry.entries()}
        fingerprints = {entry["source_id"]: entry["fingerprint"] for entry in registry.entries() if entry.get("usage_permission") == "approved"}
        store = FaissVectorStore(ROOT / config["vector_store"]["directory"], dimension=int(config["embedding"]["dimension"]))
        store.load(expected_source_fingerprints=fingerprints, index_version=int(config["vector_store"]["version"]))
        evaluation_path = ROOT / "reports/rag/step_13_5_retrieval_evaluation.json"
        evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
        approved = bool(evaluation.get("passed")) and bool(fingerprints)
        embedder = EmbeddingService(config["embedding"]["model_name"], cache_directory=ROOT / "artifacts/rag/model_cache", local_files_only=True, device="cpu", dimension=int(config["embedding"]["dimension"]))
        retrieval = config["retrieval"]
        retriever = Retriever(embedder, store, sources, top_k=int(retrieval["top_k"]), min_similarity=retrieval.get("min_similarity"), max_context_chars=int(retrieval["max_context_chars"]))
        return RagPipeline(retriever, retrieval_evaluated=approved)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, ImportError):
        return RagPipeline(None, retrieval_evaluated=False)


def service_status() -> dict[str, dict[str, Any]]:
    """Report filesystem/configuration availability without loading model weights."""
    import importlib.util

    metadata = read_metadata()
    rag_index = ROOT / "artifacts/rag/vectors.faiss"
    embedding_weights = ROOT / "artifacts/rag/model_cache/models--intfloat--multilingual-e5-small/snapshots"
    source_files = [path for path in (ROOT / "knowledge_base/raw").glob("*") if path.is_file() and not path.name.startswith(".")] if (ROOT / "knowledge_base/raw").exists() else []
    return {
        "tabular model": {"available": frozen_artifacts_verified() and bool(metadata.get("feature_schema")), "detail": "Frozen XGBoost + sigmoid calibration; freeze-record hashes match; research-only." if frozen_artifacts_verified() and metadata.get("feature_schema") else "Frozen model or metadata is missing, malformed, or failed its freeze-record integrity check."},
        "SHAP explainer": {"available": bool(MANIFEST.is_file() and (ROOT / "datasets/processed/insurance_claims/splits/development/train.csv").is_file()), "detail": "Requires the Step 9 manifest and authorized development training background; not a serialized object. SHAP is unavailable when either input is omitted."},
        "damage detector": {"available": False, "detail": "Step 10 damage-specific checkpoint and metadata are unavailable."},
        "plate detector": {"available": False, "detail": "No authorized plate-specific checkpoint is configured."},
        "EasyOCR": {"available": bool(importlib.util.find_spec("easyocr")) and (ROOT / "artifacts/ocr/easyocr/english_g2.pth").is_file(), "detail": "Local English recognition weights are used only for manually cropped plates; automatic plate localization remains unavailable."},
        "Gemini": {"available": False, "detail": "SDK/configuration only; account and region availability is unverified. Paid API calls require two explicit local gates; key presence is not shown."},
        "embedding model": {"available": any(embedding_weights.glob("*/model.safetensors")), "detail": "Local multilingual-e5-small safetensors snapshot is cached; model is loaded only when requested."},
        "FAISS index": {"available": rag_index.is_file() and (ROOT / "artifacts/rag/manifest.json").is_file(), "detail": "A persisted local vector index and integrity manifest are required."},
        "knowledge base": {"available": bool(source_files), "detail": f"{len(source_files)} local raw source file(s); permission review and retrieval evaluation gate apply."},
        "SQLite storage": {"available": True, "detail": f"Local claim database path: {CLAIM_DB.relative_to(ROOT)} (created on first claim-store use)."},
        "schema": {"available": bool(metadata.get("feature_schema", {}).get("input_features")), "detail": f"{len(metadata.get('feature_schema', {}).get('input_features', []))} frozen input fields; metadata has no numerical ranges or category allowlists." if metadata.get("feature_schema") else "Frozen model metadata is missing; claim inputs and predictions are unavailable."},
    }


def save_private_image(claim_id: str, label: str, filename: str, payload: bytes) -> str:
    """Validate and store a private image under a claim-hash-scoped directory."""
    import hashlib
    import re

    from src.computer_vision.image_validator import validate_image

    if len(payload) > 12 * 1024 * 1024:
        raise ValueError("Image exceeds the 12 MiB local upload limit.")
    validate_image(payload, filename=filename)
    safe_claim = hashlib.sha256(claim_id.encode("utf-8")).hexdigest()
    extension = Path(filename).suffix.lower()
    if extension not in {".jpg", ".jpeg", ".png", ".webp"}:
        raise ValueError("Use a JPEG, PNG, or WebP image.")
    if label not in {"before", "after"}:
        raise ValueError("Unknown evidence image type.")
    root = EVIDENCE_ROOT.resolve()
    destination = (root / safe_claim / f"{label}{extension}").resolve()
    if root not in destination.parents:
        raise ValueError("Invalid evidence destination.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(payload)
    return str(destination)


def delete_claim_images(claim: dict[str, Any]) -> None:
    """Delete only image files whose resolved paths are inside private evidence root."""
    for value in (claim.get("before_image"), claim.get("after_image")):
        if not value:
            continue
        path = Path(value).resolve()
        root = EVIDENCE_ROOT.resolve()
        if root not in path.parents:
            raise ValueError("Stored evidence path is outside the private image root.")
        path.unlink(missing_ok=True)

