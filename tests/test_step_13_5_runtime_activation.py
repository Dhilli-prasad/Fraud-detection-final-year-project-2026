from src.chatbot.gemini_client import GeminiClient
from src.rag.rag_pipeline import RagPipeline


def test_gemini_requires_both_local_gates(monkeypatch):
    monkeypatch.setenv("GEMINI_API_ENABLED", "true")
    monkeypatch.setenv("GEMINI_PAID_CALLS_APPROVED", "false")
    assert GeminiClient(api_key="not-used").enabled is False
    monkeypatch.setenv("GEMINI_PAID_CALLS_APPROVED", "true")
    assert GeminiClient(api_key="not-used").enabled is True


def test_methodology_rag_refuses_policy_questions_before_retrieval():
    class MustNotRetrieve:
        def retrieve(self, _query):
            raise AssertionError("out-of-scope question reached retrieval")

    result = RagPipeline(MustNotRetrieve(), retrieval_evaluated=True).answer("Does my policy cover theft?")
    assert result["status"] == "insufficient_knowledge"
    assert not result["source_references"]


def test_methodology_rag_allows_scoped_query_only_after_evaluation():
    class FakeRetriever:
        def retrieve(self, query):
            return {"status": "ok", "chunks": [{"content": query}], "source_references": [], "context": query}

    blocked = RagPipeline(FakeRetriever(), retrieval_evaluated=False).answer("What threshold does InsureAI use?")
    allowed = RagPipeline(FakeRetriever(), retrieval_evaluated=True).answer("What threshold does InsureAI use?")
    assert blocked["status"] == "insufficient_knowledge"
    assert allowed["status"] == "ok"
