"""A duplicate-aware, JSON-only source registry."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


class DocumentRegistry:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def entries(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        value = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
            raise ValueError("Document registry schema is invalid")
        return value

    def register(self, document: Any, *, source_url: str | None = None, title: str | None = None, publication_date: str | None = None, jurisdiction: str | None = None, usage_permission: str = "not_assessed") -> dict[str, Any]:
        entries = self.entries()
        duplicate = next((item for item in entries if item.get("fingerprint") == document.source_fingerprint), None)
        if duplicate:
            return {**duplicate, "duplicate": True}
        record = {"source_id": document.source_id, "title": title or document.title, "source_url": source_url, "publication_date": publication_date, "jurisdiction": jurisdiction, "usage_permission": usage_permission, "fingerprint": document.source_fingerprint, "document_type": document.document_type, "source_path": document.source_path, "section_count": len(document.sections)}
        entries.append(record)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(entries, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
        return {**record, "duplicate": False}

    @staticmethod
    def fingerprint(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()
