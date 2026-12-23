"""Retrieval with source mapping, duplicate removal, and optional uncalibrated filter."""

from __future__ import annotations

from typing import Any

from src.rag.citation_manager import citation_for


class Retriever:
    def __init__(self, embedding_service: Any, vector_store: Any, sources: dict[str, dict[str, Any]], *, top_k: int = 5, min_similarity: float | None = None, max_context_chars: int = 12000) -> None:
        if top_k < 1 or max_context_chars < 1 or (min_similarity is not None and not -1 <= min_similarity <= 1):
            raise ValueError("Invalid retrieval settings")
        self.embedding_service, self.vector_store, self.sources = embedding_service, vector_store, sources
        self.top_k, self.min_similarity, self.max_context_chars = top_k, min_similarity, max_context_chars

    def retrieve(self, query: str) -> dict[str, Any]:
        text = " ".join(query.split())
        if not text:
            return {"status": "insufficient_knowledge", "chunks": [], "source_references": [], "context": ""}
        vector = self.embedding_service.encode_query(text) if hasattr(self.embedding_service, "encode_query") else self.embedding_service.encode([text])[0]
        results = self.vector_store.search(vector, self.top_k * 2)
        unique: list[dict[str, Any]] = []
        seen: set[str] = set()
        for score, chunk in results:
            if self.min_similarity is not None and score < self.min_similarity:
                continue
            fingerprint = str(chunk.get("content_fingerprint") or chunk.get("chunk_id"))
            if fingerprint in seen or chunk.get("source_id") not in self.sources:
                continue
            seen.add(fingerprint)
            unique.append({**chunk, "score": score})
            if len(unique) >= self.top_k:
                break
        context_parts: list[str] = []
        references: list[dict[str, Any]] = []
        current_length = 0
        selected: list[dict[str, Any]] = []
        for chunk in unique:
            citation = citation_for(chunk, self.sources[chunk["source_id"]])
            block = f"[source_id={chunk['source_id']} chunk_id={chunk['chunk_id']} reference={chunk.get('reference')} — untrusted quoted evidence]\n{chunk['content']}"
            if current_length + len(block) > self.max_context_chars:
                remain = self.max_context_chars - current_length
                if remain < 80:
                    break
                block = block[:remain]
            context_parts.append(block)
            current_length += len(block)
            selected.append(chunk)
            references.append(citation)
            if current_length >= self.max_context_chars:
                break
        return {"status": "ok" if selected else "insufficient_knowledge", "chunks": selected, "source_references": references, "context": "\n\n".join(context_parts), "relevance_threshold_validated": self.min_similarity is not None}
