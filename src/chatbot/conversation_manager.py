"""Claim-scoped SQLite history with bounded reads and retention deletion."""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any


class ConversationManager:
    def __init__(self, path: str | Path, *, max_history_messages: int = 12, retention_days: int = 30) -> None:
        if max_history_messages < 1 or retention_days < 1:
            raise ValueError("History and retention settings must be positive")
        self.path = Path(path)
        self.max_history_messages = max_history_messages
        self.retention_days = retention_days
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS messages (message_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, claim_id TEXT, role TEXT NOT NULL CHECK(role IN ('user','assistant')), content TEXT NOT NULL, timestamp REAL NOT NULL, language TEXT, source_references TEXT NOT NULL DEFAULT '[]', structured_data TEXT NOT NULL DEFAULT '{}')")
            db.execute("CREATE INDEX IF NOT EXISTS ix_messages_scope ON messages(session_id, claim_id, timestamp)")

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=5)

    def append(self, session_id: str, claim_id: str | None, role: str, content: str, *, language: str | None = None, source_references: list[dict[str, Any]] | None = None, structured_data: dict[str, Any] | None = None) -> str:
        if not session_id or role not in {"user", "assistant"}:
            raise ValueError("Valid session_id and role are required")
        with self._connect() as db:
            existing_claims = {row[0] for row in db.execute("SELECT DISTINCT claim_id FROM messages WHERE session_id=?", (session_id,))}
            if existing_claims and existing_claims != {claim_id}:
                raise PermissionError("Session cannot cross claim boundaries")
            message_id = uuid.uuid4().hex
            db.execute("INSERT INTO messages VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", (message_id, session_id, claim_id, role, content[:4000], time.time(), language, json.dumps(source_references or [], ensure_ascii=False), json.dumps(structured_data or {}, ensure_ascii=False)))
            cutoff = time.time() - self.retention_days * 86400
            db.execute("DELETE FROM messages WHERE timestamp < ?", (cutoff,))
            return message_id

    def history(self, session_id: str, claim_id: str | None) -> list[dict[str, Any]]:
        with self._connect() as db:
            rows = db.execute("SELECT message_id, role, content, timestamp, language, source_references, structured_data FROM messages WHERE session_id=? AND claim_id IS ? ORDER BY timestamp DESC LIMIT ?", (session_id, claim_id, self.max_history_messages)).fetchall()
        return [{"message_id": row[0], "role": row[1], "content": row[2], "timestamp": row[3], "language": row[4], "source_references": json.loads(row[5]), "structured_data": json.loads(row[6])} for row in reversed(rows)]

    def delete_scope(self, session_id: str, claim_id: str | None) -> int:
        with self._connect() as db:
            cursor = db.execute("DELETE FROM messages WHERE session_id=? AND claim_id IS ?", (session_id, claim_id))
            return cursor.rowcount

    def delete_claim(self, claim_id: str) -> int:
        """Delete all local conversation rows attached to one deleted claim."""
        if not claim_id:
            raise ValueError("claim_id is required")
        with self._connect() as db:
            cursor = db.execute("DELETE FROM messages WHERE claim_id=?", (claim_id,))
            return cursor.rowcount

    def purge_expired(self) -> int:
        cutoff = time.time() - self.retention_days * 86400
        with self._connect() as db:
            cursor = db.execute("DELETE FROM messages WHERE timestamp < ?", (cutoff,))
            return cursor.rowcount
