"""RAG facade that blocks answer generation until retrieval is evaluated."""

from __future__ import annotations

from typing import Any


class RagPipeline:
    def __init__(self, retriever: Any, *, retrieval_evaluated: bool = False) -> None:
        self.retriever = retriever
        self.retrieval_evaluated = retrieval_evaluated

    def answer(self, query: str) -> dict[str, Any]:
        # This index is deliberately scoped to InsureAI research methodology.
        # It cannot support policy wording, coverage, legal, or claim procedure.
        scope_terms = (
            "insureai", "methodology", "model", "threshold", "calibrat", "shap", "explain",
            "fraud risk", "risk score", "feature", "training data", "split", "validation",
            "limitations", "visual model", "damage model", "ocr", "research",
            "పద్ధతి", "మోడల్", "థ్రెషోల్డ్", "క్యాలిబ్రేషన్", "షాప్", "వివరణ", "రిస్క్ స్కోర్",
            "పరిమితులు", "పరిశోధన", "డేటా విభజన", "శిక్షణ డేటా",
        )
        policy_terms = (
            "policy", "coverage", "cover my", "covered by", "premium", "deductible", "exclusion",
            "claim deadline", "filing deadline", "required documents", "claim procedure", "regulation",
            "irdai", "legal advice", "insurance", "insurer", "repair cost", "ಭీమా", "భీమా", "బీమా", "పాలసీ", "కవరేజ్", "గడువు", "నియమాలు",
        )
        if any(term in query.casefold() for term in policy_terms):
            return {"status": "insufficient_knowledge", "chunks": [], "source_references": [], "context": "", "message": "No authoritative policy or regulation source is indexed for this request."}
        if not any(term in query.casefold() for term in scope_terms):
            return {"status": "insufficient_knowledge", "chunks": [], "source_references": [], "context": "", "message": "This project-authored corpus does not contain authoritative insurance policy or regulation information."}
        if not self.retrieval_evaluated:
            return {"status": "insufficient_knowledge", "chunks": [], "source_references": [], "context": "", "message": "Retrieval relevance has not been evaluated on manually labeled questions."}
        try:
            return self.retriever.retrieve(query)
        except RuntimeError:
            return {"status": "insufficient_knowledge", "chunks": [], "source_references": [], "context": "", "message": "The approved local embedding model or FAISS runtime is unavailable."}
