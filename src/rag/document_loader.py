"""Bounded, text-only document extraction with source locations."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class LoadedDocument:
    source_id: str
    title: str
    source_path: str
    source_fingerprint: str
    document_type: str
    sections: tuple[dict[str, Any], ...]
    metadata: dict[str, Any]


class DocumentLoader:
    ALLOWED = {".pdf", ".docx", ".txt", ".md"}

    def __init__(self, max_file_bytes: int = 20_000_000) -> None:
        if max_file_bytes < 1:
            raise ValueError("max_file_bytes must be positive")
        self.max_file_bytes = max_file_bytes

    def load(self, path: str | Path, *, source_id: str | None = None, metadata: dict[str, Any] | None = None) -> LoadedDocument:
        file = Path(path).expanduser().resolve()
        if file.suffix.lower() not in self.ALLOWED:
            raise ValueError("Only PDF, DOCX, TXT, and Markdown are supported")
        if not file.is_file() or file.stat().st_size == 0:
            raise ValueError("Document is missing or empty")
        if file.stat().st_size > self.max_file_bytes:
            raise ValueError("Document exceeds configured size limit")
        raw = file.read_bytes()
        if b"\x00" in raw and file.suffix.lower() in {".txt", ".md"}:
            raise ValueError("Text document contains binary data")
        suffix = file.suffix.lower()
        sections: list[dict[str, Any]] = []
        try:
            if suffix in {".txt", ".md"}:
                text = raw.decode("utf-8-sig").strip()
                if text:
                    sections.append({"text": text, "reference": {"kind": "section", "value": "document"}})
            elif suffix == ".pdf":
                try:
                    import pymupdf
                except ImportError as error:
                    raise RuntimeError("PyMuPDF is required for PDF ingestion") from error
                try:
                    with pymupdf.open(stream=raw, filetype="pdf") as pdf:
                        for index, page in enumerate(pdf, 1):
                            text = page.get_text("text").strip()
                            if text:
                                sections.append({"text": text, "reference": {"kind": "page", "value": index}})
                except Exception as error:
                    raise ValueError("PDF document is unreadable or encrypted") from error
            else:
                try:
                    from docx import Document
                except ImportError as error:
                    raise RuntimeError("python-docx is required for DOCX ingestion") from error
                try:
                    document = Document(str(file))
                except Exception as error:
                    raise ValueError("DOCX document is unreadable or malformed") from error
                current_heading = "document"
                for index, paragraph in enumerate(document.paragraphs, 1):
                    text = paragraph.text.strip()
                    if not text:
                        continue
                    style = getattr(paragraph.style, "name", "")
                    if style and style.lower().startswith("heading"):
                        current_heading = text[:200]
                    sections.append({"text": text, "reference": {"kind": "paragraph", "value": index, "section": current_heading}})
                for table_index, table in enumerate(document.tables, 1):
                    for row_index, row in enumerate(table.rows, 1):
                        text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                        if text:
                            sections.append({"text": text, "reference": {"kind": "table_row", "value": f"{table_index}.{row_index}"}})
        except (UnicodeDecodeError, OSError) as error:
            raise ValueError("Document is unreadable") from error
        if not sections:
            raise ValueError("Document contains no extractable text; scanned PDFs need authorized OCR first")
        fingerprint = hashlib.sha256(raw).hexdigest()
        return LoadedDocument(source_id or fingerprint[:24], file.name, file.name, fingerprint, suffix[1:], tuple(sections), dict(metadata or {}))
