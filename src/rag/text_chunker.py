"""Boundary-aware token-count chunking with deterministic IDs."""

from __future__ import annotations

import hashlib
import re
from typing import Any


TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


class TextChunker:
    def __init__(self, target_tokens: int = 400, overlap_tokens: int = 60, max_model_tokens: int = 128) -> None:
        if target_tokens < 1 or overlap_tokens < 0 or overlap_tokens >= target_tokens or max_model_tokens < 1:
            raise ValueError("Invalid chunk token limits")
        self.target_tokens = min(target_tokens, max_model_tokens)
        self.overlap_tokens = min(overlap_tokens, self.target_tokens - 1)

    def chunk(self, document: Any) -> list[dict[str, Any]]:
        output: list[dict[str, Any]] = []
        for section_index, section in enumerate(document.sections):
            tokens = TOKEN_RE.findall(str(section["text"]))
            start = 0
            while start < len(tokens):
                end = min(start + self.target_tokens, len(tokens))
                content = " ".join(tokens[start:end]).strip()
                if content:
                    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
                    chunk_id = hashlib.sha256(f"{document.source_id}:{section_index}:{start}:{digest}".encode()).hexdigest()[:32]
                    output.append({"chunk_id": chunk_id, "source_id": document.source_id, "reference": dict(section.get("reference", {})), "content": content, "content_fingerprint": digest, "token_count": end - start})
                if end == len(tokens):
                    break
                start = end - self.overlap_tokens
        return output
