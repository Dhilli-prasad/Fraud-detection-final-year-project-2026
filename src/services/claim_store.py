"""Local, claim-scoped SQLite storage for the Streamlit research prototype."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any


class ClaimStore:
    """Store draft/assessment records with parameterized and claim-scoped access."""

    def __init__(self, path: str | Path, *, retention_days: int = 365) -> None:
        if retention_days < 1:
            raise ValueError("retention_days must be positive")
        self.path = Path(path).resolve()
        self.retention_days = retention_days
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS claims (
                claim_id TEXT PRIMARY KEY, status TEXT NOT NULL,
                registration TEXT, features_json TEXT NOT NULL,
                before_image TEXT, after_image TEXT,
                assessment_json TEXT, explanation_json TEXT,
                visual_json TEXT, verification_json TEXT,
                created_at REAL NOT NULL, updated_at REAL NOT NULL
            )""")
            db.execute("CREATE INDEX IF NOT EXISTS ix_claims_updated ON claims(updated_at DESC)")

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        return connection

    @staticmethod
    def _json(value: Any) -> str:
        return json.dumps(value, ensure_ascii=False, allow_nan=False)

    def save(self, claim_id: str, *, status: str = "draft", registration: str | None = None,
             features: dict[str, Any] | None = None, before_image: str | None = None,
             after_image: str | None = None, assessment: dict[str, Any] | None = None,
             explanation: dict[str, Any] | None = None, visual: dict[str, Any] | None = None,
             verification: dict[str, Any] | None = None) -> None:
        claim_id = claim_id.strip()
        if not claim_id or len(claim_id) > 100 or status not in {"draft", "pending", "assessed"}:
            raise ValueError("A valid claim ID and status are required")
        now = time.time()
        values = (status, registration, self._json(features or {}), before_image, after_image,
                  self._json(assessment) if assessment is not None else None,
                  self._json(explanation) if explanation is not None else None,
                  self._json(visual) if visual is not None else None,
                  self._json(verification) if verification is not None else None, now)
        with self._connect() as db:
            db.execute("""INSERT INTO claims VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(claim_id) DO UPDATE SET status=excluded.status,
                registration=COALESCE(excluded.registration, claims.registration), features_json=excluded.features_json,
                before_image=COALESCE(excluded.before_image, claims.before_image),
                after_image=COALESCE(excluded.after_image, claims.after_image),
                assessment_json=COALESCE(excluded.assessment_json, claims.assessment_json),
                explanation_json=COALESCE(excluded.explanation_json, claims.explanation_json),
                visual_json=COALESCE(excluded.visual_json, claims.visual_json),
                verification_json=COALESCE(excluded.verification_json, claims.verification_json),
                updated_at=excluded.updated_at""",
                (claim_id, *values[:9], now, now))

    def get(self, claim_id: str) -> dict[str, Any] | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM claims WHERE claim_id=?", (claim_id,)).fetchone()
        return self._decode(row) if row else None

    def list(self, *, query: str = "", status: str | None = None) -> list[dict[str, Any]]:
        clauses, params = [], []
        if query.strip():
            clauses.append("(claim_id LIKE ? OR registration LIKE ?)")
            token = f"%{query.strip()}%"
            params.extend([token, token])
        if status and status != "all":
            clauses.append("status=?")
            params.append(status)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        with self._connect() as db:
            rows = db.execute("SELECT * FROM claims" + where + " ORDER BY updated_at DESC", params).fetchall()
        return [self._decode(row) for row in rows]

    def delete(self, claim_id: str) -> bool:
        with self._connect() as db:
            cursor = db.execute("DELETE FROM claims WHERE claim_id=?", (claim_id,))
        return cursor.rowcount > 0

    def purge_expired(self) -> int:
        cutoff = time.time() - self.retention_days * 86400
        with self._connect() as db:
            cursor = db.execute("DELETE FROM claims WHERE updated_at < ?", (cutoff,))
        return cursor.rowcount

    @staticmethod
    def _decode(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        item["features"] = json.loads(item.pop("features_json"))
        for name in ("assessment", "explanation", "visual", "verification"):
            raw = item.pop(name + "_json")
            item[name] = json.loads(raw) if raw else None
        return item

