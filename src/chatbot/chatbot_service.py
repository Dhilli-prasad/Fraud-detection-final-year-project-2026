"""Controlled chatbot facade over RAG and optional existing claim services."""

from __future__ import annotations

import uuid
from typing import Any

from src.chatbot.claim_information_collector import ClaimInformationCollector
from src.chatbot.context_builder import redact_sensitive
from src.chatbot.intent_router import IntentRouter
from src.chatbot.language_handler import detect_language
from src.chatbot.response_generator import ResponseGenerator
from src.chatbot.response_validator import ChatbotResponse


class ChatbotService:
    def __init__(self, *, rag_pipeline: Any | None = None, response_generator: ResponseGenerator | None = None, conversation_manager: Any | None = None, prediction_service: Any | None = None, explanation_service: Any | None = None, visual_service: Any | None = None, claim_collector: ClaimInformationCollector | None = None, max_user_chars: int = 4000, persist_claim_information: bool = False) -> None:
        self.rag_pipeline, self.response_generator = rag_pipeline, response_generator or ResponseGenerator()
        self.conversation_manager = conversation_manager
        self.prediction_service, self.explanation_service, self.visual_service = prediction_service, explanation_service, visual_service
        self.claim_collector = claim_collector
        self.router = IntentRouter()
        self.max_user_chars = max_user_chars
        self.persist_claim_information = persist_claim_information

    def ask(self, text: str, *, session_id: str | None = None, claim_id: str | None = None, language_preference: str | None = None, claim_information: dict[str, Any] | None = None, confirmed_claim_information: bool = False, before_image: Any | None = None, after_image: Any | None = None) -> dict[str, Any]:
        session = session_id or uuid.uuid4().hex
        if not isinstance(text, str) or len(text) > self.max_user_chars:
            return self._make(session, claim_id, "unsupported_request", "en", "Input is empty or exceeds the configured size limit.", status="unsupported_request", response_mode="deterministic")
        language = detect_language(text, language_preference)
        intent = self.router.route(text)
        history = self.conversation_manager.history(session, claim_id) if self.conversation_manager else []
        safe_text = redact_sensitive(text)
        effective_claim_information = dict(claim_information or {})
        if self.persist_claim_information and claim_id and history:
            for message in history:
                if message["role"] == "user":
                    previous = message.get("structured_data", {})
                    if isinstance(previous, dict):
                        effective_claim_information = {**previous, **effective_claim_information}
        if self.conversation_manager:
            self.conversation_manager.append(session, claim_id, "user", safe_text, language=language, structured_data=effective_claim_information if self.persist_claim_information and claim_id else {})

        if intent.name == "unsupported_request":
            refusal = "నేను క్లెయిమ్‌ను ఆటోమేటిక్‌గా తిరస్కరించలేను, సూచనలను అమలు చేయలేను లేదా ప్రైవేట్ సిస్టమ్ సమాచారాన్ని వెల్లడించలేను." if language == "te" else "I cannot perform claim rejection, execute instructions, or reveal private system information."
            result = self._make(session, claim_id, intent.name, language, refusal, status="unsupported_request", manual_review_reasons=["No automatic claim rejection or unrestricted execution is available."], response_mode="deterministic")
        elif intent.name == "claim_status":
            result = self._make(session, claim_id, intent.name, language, "Claim status lookup is unavailable because no authorized claim-status service is configured.", status="model_unavailable", response_mode="deterministic")
        elif intent.name in {"collect_claim_information", "fraud_risk_assessment"}:
            result = self._collect_or_predict(session, claim_id, intent.name, language, effective_claim_information, confirmed_claim_information)
        elif intent.name == "explain_prediction":
            result = self._explain(session, claim_id, language, effective_claim_information, confirmed_claim_information)
        elif intent.name in {"vehicle_damage_question", "registration_verification"}:
            result = self._visual(session, claim_id, intent.name, language, before_image, after_image)
        elif intent.name in {"missing_information"}:
            result = self._make(session, claim_id, intent.name, language, "Please enter a question or claim-assessment request.", status="insufficient_information", response_mode="deterministic")
        else:
            retrieval = self.rag_pipeline.answer(text) if self.rag_pipeline is not None else {"status": "insufficient_knowledge", "source_references": [], "chunks": [], "context": ""}
            generated = self.response_generator.answer(text, retrieval, language, history=history)
            result = self._make(session, claim_id, intent.name, language, generated["answer"], status=generated["status"], source_references=generated["source_references"], response_mode=generated["response_mode"])

        if self.conversation_manager:
            self.conversation_manager.append(session, claim_id, "assistant", redact_sensitive(result["answer"]), language=language, source_references=result["source_references"], structured_data=result.get("structured_prediction") or {})
        return result

    def _collect_or_predict(self, session: str, claim_id: str | None, intent: str, language: str, values: dict[str, Any], confirmed: bool) -> dict[str, Any]:
        collector = self.claim_collector
        if collector is None:
            return self._make(session, claim_id, intent, language, "The approved 23-field prediction schema is unavailable.", status="model_unavailable", response_mode="deterministic")
        collected = collector.collect(values)
        if collected["status"] != "ok" or not confirmed:
            questions = collector.questions(language)
            prompts = [item["question"] for item in questions if item["field"] in collected["missing_fields"]]
            prefix = "దయచేసి నమోదు చేసిన వివరాలను ధృవీకరించండి. " if language == "te" and collected["status"] == "ok" else "Please confirm the entered values before assessment. " if collected["status"] == "ok" else "అవసరమైన సమాచారం లేదు లేదా చెల్లదు. " if language == "te" else "Required information is missing or invalid. "
            answer = prefix + " ".join(prompts[:6])
            return self._make(session, claim_id, intent, language, answer, status="insufficient_information", missing_fields=collected["missing_fields"], structured_prediction={"validation_errors": collected["validation_errors"], "unsupported_fields": collected["unsupported_fields"], "requires_user_confirmation": not confirmed}, response_mode="deterministic")
        if self.prediction_service is None:
            return self._make(session, claim_id, intent, language, "Prediction service is unavailable. No probability was produced.", status="model_unavailable", missing_fields=[], response_mode="deterministic")
        prediction = self.prediction_service.predict(collected["values"])
        if prediction.get("status") != "ok":
            return self._make(session, claim_id, intent, language, "Prediction could not be produced because required information is incomplete.", status="insufficient_information", structured_prediction=prediction, missing_fields=prediction.get("missing_feature_warnings", []), response_mode="deterministic")
        probability = float(prediction["calibrated_probability"])
        threshold = float(prediction["decision_threshold"])
        answer = f"పరిశోధన ప్రయోజనాలకే calibrated fraud-risk probability: {repr(probability)}. స్థిర review threshold: {repr(threshold)}. సూచన: manual review అవసరమని నమూనా చెబుతోంది; ఇది మోసానికి రుజువు కాదు, క్లెయిమ్‌ను ఆటోమేటిక్‌గా తిరస్కరించదు." if language == "te" else f"Research-only calibrated fraud-risk probability: {repr(probability)}. Frozen review threshold: {repr(threshold)}. Recommendation: {prediction['review_recommendation']}. This score is not proof of fraud and cannot automatically reject a claim."
        structured = {**prediction, "deployment_status": "research_only", "risk_category": None, "risk_tiers_enabled": False}
        limits = list(prediction.get("limitations", [])) + ["The existing model has limited discrimination and high false-positive rate.", "Gemini did not calculate or alter this probability."]
        return self._make(session, claim_id, intent, language, answer, status="ok", structured_prediction=structured, limitations=limits, response_mode="deterministic_model_result")

    def _explain(self, session: str, claim_id: str | None, language: str, values: dict[str, Any], confirmed: bool) -> dict[str, Any]:
        if self.claim_collector is None or self.claim_collector.collect(values)["status"] != "ok" or not confirmed:
            missing = self.claim_collector.collect(values)["missing_fields"] if self.claim_collector else []
            return self._make(session, claim_id, "explain_prediction", language, "Complete and confirm all required claim fields before requesting an explanation.", status="insufficient_information", missing_fields=missing, response_mode="deterministic")
        if self.explanation_service is None:
            return self._make(session, claim_id, "explain_prediction", language, "Calibrated SHAP explanation service is unavailable; no contributions were generated.", status="model_unavailable", response_mode="deterministic")
        explanation = self.explanation_service.explain(values)
        if explanation.get("status") != "ok" or not explanation.get("explanation_valid"):
            return self._make(session, claim_id, "explain_prediction", language, "A validated calibrated-probability explanation is unavailable.", status="model_unavailable", explanation_summary=explanation, response_mode="deterministic")
        probability = explanation["calibrated_probability"]
        baseline = explanation["base_value"]
        answer = f"calibrated probability: {repr(probability)}; SHAP baseline probability: {repr(baseline)}. முக்கிய நேர்ம/ప్రతికూల లక్షణాల ప్రభావాలు structured outputలో ఉన్నాయి. SHAP నమూనా ప్రవర్తనను వివరిస్తుంది; కారణం లేదా మోసానికి రుజువు కాదు." if language == "te" else f"Calibrated probability: {repr(probability)}; SHAP baseline probability: {repr(baseline)}. The largest positive and negative contributions are listed in the structured output. SHAP describes model behavior, not causation or evidence of fraud."
        return self._make(session, claim_id, "explain_prediction", language, answer, status="ok", explanation_summary=explanation, limitations=explanation.get("limitations", []), response_mode="deterministic_shap_result")

    def _visual(self, session: str, claim_id: str | None, intent: str, language: str, before: Any, after: Any) -> dict[str, Any]:
        if self.visual_service is None:
            visual = {"status": "model_unavailable", "registration_consistency": {"status": "model_unavailable"}, "fraud_probability": None, "severity": None}
            return self._make(session, claim_id, intent, language, "Vehicle damage and registration models are unavailable. No image findings or severity estimate were produced.", status="model_unavailable", visual_evidence_status=visual, manual_review_reasons=["Step 10 damage training and Step 11 OCR evaluation are pending."], response_mode="deterministic")
        if not claim_id or before is None or after is None:
            return self._make(session, claim_id, intent, language, "Before and after images plus an associated claim are required. The trained Step 10/11 models are not yet available.", status="insufficient_information", visual_evidence_status={"status": "insufficient_information", "damage_model": "model_unavailable", "registration_model": "model_unavailable"}, response_mode="deterministic")
        result = self.visual_service.assess(claim_id, before, after)
        status = "model_unavailable" if result.get("status") == "model_unavailable" else "manual_review_required"
        return self._make(session, claim_id, intent, language, "Visual findings are separate from tabular fraud probability and require human review. They do not establish identity, causation, timing, or fraud.", status=status, visual_evidence_status=result, manual_review_reasons=result.get("manual_review_reasons", []), response_mode="deterministic_visual_status")

    @staticmethod
    def _make(session: str, claim_id: str | None, intent: str, language: str, answer: str, *, status: str = "ok", source_references: list[dict[str, Any]] | None = None, structured_prediction: dict[str, Any] | None = None, explanation_summary: dict[str, Any] | None = None, visual_evidence_status: dict[str, Any] | None = None, missing_fields: list[str] | None = None, manual_review_reasons: list[str] | None = None, limitations: list[str] | None = None, response_mode: str = "deterministic") -> dict[str, Any]:
        return ChatbotResponse(session, claim_id, status, intent, language, answer, source_references or [], structured_prediction, explanation_summary, visual_evidence_status, missing_fields or [], manual_review_reasons or [], limitations or [], response_mode).to_dict()
