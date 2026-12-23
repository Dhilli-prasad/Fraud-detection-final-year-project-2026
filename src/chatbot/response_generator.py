"""Hybrid answer generation with deterministic critical-result rendering."""

from __future__ import annotations

import json
from typing import Any

from src.chatbot.context_builder import SYSTEM_INSTRUCTION, redact_sensitive


class ResponseGenerator:
    def __init__(self, gemini_client: Any | None = None, *, max_context_chars: int = 12000) -> None:
        self.gemini_client = gemini_client
        self.max_context_chars = max_context_chars

    def answer(self, question: str, retrieval: dict[str, Any], language: str, *, history: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        if retrieval.get("status") != "ok" or not retrieval.get("chunks"):
            return {"status": "insufficient_knowledge", "answer": self._missing(language), "source_references": [], "response_mode": "deterministic"}
        evidence = str(retrieval.get("context", ""))[:self.max_context_chars]
        evidence = redact_sensitive(evidence)
        history_text = "\n".join(f"{item['role']}: {redact_sensitive(str(item['content']))}" for item in (history or [])[-6:])
        safe_question = redact_sensitive(question)
        prompt_text = (f"Recent conversation:\n{history_text}\n\n" if history_text else "") + safe_question
        if self.gemini_client is not None:
            result = self.gemini_client.generate(user_text=prompt_text, context=evidence, language=language, system_instruction=SYSTEM_INSTRUCTION)
            if result.status == "ok":
                parsed = self._parse(result.text or "")
                if parsed is not None:
                    allowed_ids = {item["source_id"] for item in retrieval.get("source_references", [])}
                    if all(item in allowed_ids for item in parsed["cited_source_ids"]):
                        cited = set(parsed["cited_source_ids"])
                        references = [item for item in retrieval["source_references"] if item["source_id"] in cited]
                        return {"status": "ok", "answer": parsed["answer"], "source_references": references, "response_mode": "gemini_grounded"}
        excerpts = [chunk["content"][:700] for chunk in retrieval["chunks"][:2]]
        fallback = self._fallback(language, excerpts)
        return {"status": "ok", "answer": fallback, "source_references": retrieval["source_references"], "response_mode": "deterministic_evidence_fallback"}

    @staticmethod
    def _parse(text: str) -> dict[str, Any] | None:
        try:
            value = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            return None
        if not isinstance(value, dict) or not isinstance(value.get("answer"), str) or not value["answer"].strip():
            return None
        ids = value.get("cited_source_ids")
        if not isinstance(ids, list) or any(not isinstance(item, str) for item in ids):
            return None
        return {"answer": value["answer"].strip(), "cited_source_ids": ids}

    @staticmethod
    def _fallback(language: str, excerpts: list[str]) -> str:
        evidence = "\n\n".join(excerpts)
        if language == "te":
            return "ఈ సమాధానం అందుబాటులో ఉన్న మూల పత్రాల ఆధారంగా మాత్రమే ఉంది.\n\n" + evidence
        if language in {"te-en", "romanized-te"}:
            return "Retrieved source text (మూల పత్రాల సమాచారం):\n\n" + evidence
        return "Based only on the retrieved source text; confirm policy-specific details with your insurer:\n\n" + evidence

    @staticmethod
    def _missing(language: str) -> str:
        if language == "te":
            return "ఈ ప్రశ్నకు సమాధానం ఇవ్వడానికి ధృవీకరించిన సమాచారం అందుబాటులో లేదు. దయచేసి మీ బీమా సంస్థను సంప్రదించండి."
        if language in {"te-en", "romanized-te"}:
            return "Verified source information is unavailable (ధృవీకరించిన సమాచారం లేదు). Please contact your insurer."
        return "I do not have verified source information for this question. Please confirm with your insurer or an authoritative source."
