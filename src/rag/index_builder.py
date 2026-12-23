"""Explicit local corpus indexing; never downloads documents or models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.rag.document_loader import DocumentLoader
from src.rag.document_registry import DocumentRegistry
from src.rag.text_chunker import TextChunker


class IndexBuilder:
    def __init__(self, loader: DocumentLoader, registry: DocumentRegistry, chunker: TextChunker, embedding_service: Any, vector_store: Any) -> None:
        self.loader, self.registry, self.chunker = loader, registry, chunker
        self.embedding_service, self.vector_store = embedding_service, vector_store

    def build(self, paths: list[str | Path], *, source_metadata: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
        documents, chunks, fingerprints = [], [], {}
        seen_fingerprints: set[str] = set()
        metadata_map = source_metadata or {}
        for path in paths:
            loaded = self.loader.load(path, metadata=metadata_map.get(Path(path).name))
            record = self.registry.register(loaded, **metadata_map.get(Path(path).name, {}))
            if record.get("usage_permission") not in {"approved", "research_use_permitted"}:
                raise PermissionError(f"Document {loaded.title!r} lacks an approved usage permission record")
            # Registry duplicates are expected when rebuilding an index from
            # unchanged approved sources. Deduplicate repeated paths within this
            # build, but include previously registered documents in the new index.
            if loaded.source_fingerprint in seen_fingerprints:
                continue
            seen_fingerprints.add(loaded.source_fingerprint)
            documents.append(loaded)
            fingerprints[loaded.source_id] = loaded.source_fingerprint
            chunks.extend(self.chunker.chunk(loaded))
        if not chunks:
            raise ValueError("No extractable chunks were produced")
        vectors = self.embedding_service.encode_chunks(chunks)
        self.vector_store.build(vectors, chunks)
        self.vector_store.save(source_fingerprints=fingerprints)
        return {"document_count": len(documents), "chunk_count": len(chunks), "source_fingerprints": fingerprints, "index_version": 1}
