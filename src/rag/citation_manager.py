"""Stable citation objects derived from retrieved chunks only."""

from __future__ import annotations

from typing import Any


def citation_for(chunk: dict[str, Any], source: dict[str, Any]) -> dict[str, Any]:
    if chunk.get("source_id") != source.get("source_id"):
        raise ValueError("Citation source does not match the retrieved chunk")
    return {"source_id": source["source_id"], "title": source.get("title"), "source_url": source.get("source_url"), "publication_date": source.get("publication_date"), "jurisdiction": source.get("jurisdiction"), "page_or_section": chunk.get("reference"), "chunk_id": chunk.get("chunk_id")}
