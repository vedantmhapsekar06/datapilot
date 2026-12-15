"""On-disk LLM response cache keyed on a hash of (provider, model, prompt, options).

Makes repeated questions and benchmark reruns free, which matters on Groq's free tier.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def cache_key(**parts: Any) -> str:
    """Return a stable SHA-256 hex key for the given request parts."""
    payload = json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ResponseCache:
    """A tiny SQLite key/value store. Safe to share across threads."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS responses ("
                " key TEXT PRIMARY KEY, model TEXT NOT NULL, response TEXT NOT NULL,"
                " created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=10)

    def get(self, key: str) -> str | None:
        """Return the cached response for `key`, or None."""
        try:
            with self._lock, self._connect() as conn:
                row = conn.execute(
                    "SELECT response FROM responses WHERE key = ?", (key,)
                ).fetchone()
        except sqlite3.Error as exc:  # a broken cache must never break a run
            logger.warning("LLM cache read failed: %s", exc)
            return None
        return row[0] if row else None

    def set(self, key: str, model: str, response: str) -> None:
        """Store a response. Failures are logged and ignored."""
        try:
            with self._lock, self._connect() as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO responses (key, model, response) VALUES (?, ?, ?)",
                    (key, model, response),
                )
        except sqlite3.Error as exc:
            logger.warning("LLM cache write failed: %s", exc)
