"""Turning an upload into a session, and wiring every component from config."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from datapilot.config import Settings
from datapilot.data import DataLoadError, build_profile, load_table, validate_upload
from datapilot.llm import LLMClient, build_llm_client
from datapilot.pipeline.orchestrator import Orchestrator
from datapilot.sandbox import Executor, SubprocessExecutor
from datapilot.schemas import new_id
from datapilot.storage import SessionRecord, Storage, utc_now

logger = logging.getLogger(__name__)


@dataclass
class Services:
    """Everything the API and the benchmark need, built once from config."""

    settings: Settings
    storage: Storage
    llm: LLMClient
    executor: Executor
    orchestrator: Orchestrator

    @property
    def artifacts_dir(self) -> Path:
        return self.settings.resolve(self.settings.storage.artifacts_dir)

    @property
    def chart_dir(self) -> Path:
        return self.artifacts_dir / "charts"


def build_services(
    settings: Settings,
    llm: LLMClient | None = None,
    executor: Executor | None = None,
) -> Services:
    """Build storage, LLM client, executor and orchestrator. Tests inject fakes via arguments."""
    storage = Storage(settings.resolve(settings.storage.db_path))
    artifacts = settings.resolve(settings.storage.artifacts_dir)
    llm = llm or build_llm_client(settings)
    executor = executor or SubprocessExecutor(settings.sandbox, artifacts / "mplconfig")
    orchestrator = Orchestrator(settings, llm, executor, storage)
    return Services(settings, storage, llm, executor, orchestrator)


def create_session(services: Services, file_name: str, content: bytes) -> SessionRecord:
    """Validate, load and profile an upload, then persist it as a new session.

    Raises DataLoadError (with a user-facing message) for anything wrong with the file.
    """
    settings = services.settings
    safe_name = Path(file_name or "upload").name
    ext = validate_upload(safe_name, len(content), settings.data)
    session_id = new_id()
    session_dir = services.artifacts_dir / "sessions" / session_id
    session_dir.mkdir(parents=True, exist_ok=True)
    upload_path = session_dir / f"upload{ext}"
    upload_path.write_bytes(content)
    try:
        df = load_table(upload_path, settings.data)
    except DataLoadError:
        upload_path.unlink(missing_ok=True)
        raise
    data_path = session_dir / "data.pkl"
    df.to_pickle(data_path)
    profile = build_profile(df, safe_name, settings.profile)
    record = SessionRecord(
        id=session_id,
        file_name=safe_name,
        data_path=data_path,
        profile=profile,
        created_at=utc_now(),
    )
    services.storage.create_session(record)
    logger.info("Session %s created: %s (%d rows)", session_id, safe_name, profile.n_rows)
    return record
