"""SQLite storage for sessions, runs and code attempts (stdlib sqlite3, one file)."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from datapilot.schemas import DataProfile, RunTrace

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id           TEXT PRIMARY KEY,
    file_name    TEXT NOT NULL,
    data_path    TEXT NOT NULL,
    profile_json TEXT NOT NULL,
    created_at   TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS runs (
    id          TEXT PRIMARY KEY,
    session_id  TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    question    TEXT NOT NULL,
    mode        TEXT NOT NULL,
    status      TEXT,
    verdict     TEXT,
    answer      TEXT,
    plan_json   TEXT,
    llm_calls   INTEGER NOT NULL DEFAULT 0,
    cache_hits  INTEGER NOT NULL DEFAULT 0,
    latency_ms  INTEGER NOT NULL DEFAULT 0,
    trace_json  TEXT NOT NULL,
    created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS attempts (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id       TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    attempt      INTEGER NOT NULL,
    role         TEXT NOT NULL,
    code         TEXT NOT NULL,
    feedback     TEXT,
    ok           INTEGER,
    blocked      INTEGER,
    timed_out    INTEGER,
    stdout       TEXT,
    stderr       TEXT,
    error        TEXT,
    checks_json  TEXT NOT NULL,
    duration_ms  INTEGER,
    created_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_runs_session ON runs(session_id);
CREATE INDEX IF NOT EXISTS idx_attempts_run ON attempts(run_id);
"""


@dataclass(frozen=True)
class SessionRecord:
    """An uploaded file: where its pickled DataFrame lives and its profile."""

    id: str
    file_name: str
    data_path: Path
    profile: DataProfile
    created_at: str


class Storage:
    """Thin repository over SQLite. Opens a connection per operation (thread-safe)."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    # sessions ----------------------------------------------------------------------------------

    def create_session(self, record: SessionRecord) -> None:
        """Insert a new session."""
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO sessions (id, file_name, data_path, profile_json, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    record.id,
                    record.file_name,
                    str(record.data_path),
                    record.profile.model_dump_json(),
                    record.created_at,
                ),
            )

    def get_session(self, session_id: str) -> SessionRecord | None:
        """Return the session, or None if it does not exist."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        if row is None:
            return None
        return SessionRecord(
            id=row["id"],
            file_name=row["file_name"],
            data_path=Path(row["data_path"]),
            profile=DataProfile.model_validate_json(row["profile_json"]),
            created_at=row["created_at"],
        )

    # runs --------------------------------------------------------------------------------------

    def save_run(self, trace: RunTrace) -> None:
        """Insert or replace a run and all its attempts."""
        with self._connect() as conn:
            conn.execute("DELETE FROM attempts WHERE run_id = ?", (trace.run_id,))
            conn.execute(
                "INSERT OR REPLACE INTO runs (id, session_id, question, mode, status, verdict, "
                "answer, plan_json, llm_calls, cache_hits, latency_ms, trace_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    trace.run_id,
                    trace.session_id,
                    trace.question,
                    trace.mode,
                    trace.status.value if trace.status else None,
                    trace.verdict.status.value if trace.verdict else None,
                    trace.answer,
                    trace.plan.model_dump_json() if trace.plan else None,
                    trace.llm_calls,
                    trace.cache_hits,
                    trace.latency_ms,
                    trace.model_dump_json(),
                    trace.created_at.isoformat(),
                ),
            )
            conn.executemany(
                "INSERT INTO attempts (run_id, attempt, role, code, feedback, ok, blocked, "
                "timed_out, stdout, stderr, error, checks_json, duration_ms, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        trace.run_id,
                        a.attempt,
                        a.role.value,
                        a.code,
                        a.feedback,
                        int(a.execution.ok) if a.execution else None,
                        int(a.execution.blocked) if a.execution else None,
                        int(a.execution.timed_out) if a.execution else None,
                        a.execution.stdout if a.execution else None,
                        a.execution.stderr if a.execution else None,
                        a.execution.error if a.execution else None,
                        json.dumps([c.model_dump(mode="json") for c in a.checks]),
                        a.execution.duration_ms if a.execution else None,
                        a.created_at.isoformat(),
                    )
                    for a in trace.attempts
                ],
            )

    def get_run(self, session_id: str, run_id: str) -> RunTrace | None:
        """Return the full trace of a run in a session, or None."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT trace_json FROM runs WHERE id = ? AND session_id = ?",
                (run_id, session_id),
            ).fetchone()
        return RunTrace.model_validate_json(row["trace_json"]) if row else None

    def count_attempts(self, run_id: str) -> int:
        """Number of stored attempts for a run (used by tests and diagnostics)."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM attempts WHERE run_id = ?", (run_id,)
            ).fetchone()
        return int(row["n"])


def utc_now() -> str:
    """Current UTC time as ISO 8601."""
    return datetime.now(UTC).isoformat()
