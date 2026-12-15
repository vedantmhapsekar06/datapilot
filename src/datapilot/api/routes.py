"""HTTP routes. All handlers return Pydantic models or clear JSON errors, never stack traces."""

from __future__ import annotations

import re

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse

from datapilot import __version__
from datapilot.data import DataLoadError
from datapilot.pipeline import Services, create_session
from datapilot.schemas import (
    AnswerResponse,
    AskRequest,
    HealthResponse,
    RunTrace,
    SessionResponse,
)

router = APIRouter()

_CHART_NAME = re.compile(r"^[A-Za-z0-9_\-]+\.png$")
_ID = re.compile(r"^[a-f0-9]{32}$")


def _services(request: Request) -> Services:
    return request.app.state.services


def _check_id(value: str, what: str) -> None:
    if not _ID.match(value):
        raise HTTPException(status_code=404, detail=f"{what} not found")


@router.get("/api/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    """Liveness plus which LLM backends are configured (never the key itself)."""
    settings = _services(request).settings
    return HealthResponse(
        status="ok",
        version=__version__,
        llm_primary=settings.llm.primary,
        llm_key_configured=settings.groq_api_key is not None,
        ollama_enabled=settings.ollama.enabled,
    )


@router.post("/api/sessions", response_model=SessionResponse)
async def upload(request: Request, file: UploadFile = File(...)) -> SessionResponse:  # noqa: B008
    """Upload a CSV/XLSX file. Returns the session id and the data profile."""
    services = _services(request)
    limit = services.settings.data.max_upload_mb * 1024 * 1024
    content = await file.read(limit + 1)
    if len(content) > limit:
        raise HTTPException(
            status_code=413,
            detail=f"The file is larger than the {services.settings.data.max_upload_mb} MB limit.",
        )
    try:
        record = await run_in_threadpool(create_session, services, file.filename or "", content)
    except DataLoadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    profile = record.profile
    return SessionResponse(
        session_id=record.id,
        file_name=record.file_name,
        n_rows=profile.n_rows,
        n_cols=profile.n_cols,
        profile=profile,
    )


@router.post("/api/sessions/{session_id}/ask", response_model=AnswerResponse)
def ask(session_id: str, body: AskRequest, request: Request) -> AnswerResponse:
    """Ask a question about a session's data. Runs the full verified pipeline."""
    services = _services(request)
    _check_id(session_id, "Session")
    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="The question is empty.")
    limit = services.settings.api.max_question_chars
    if len(question) > limit:
        raise HTTPException(status_code=422, detail=f"Questions are limited to {limit} characters.")
    session = services.storage.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found. Upload the file again.")
    return services.orchestrator.ask(session, question)


@router.get("/api/sessions/{session_id}/runs/{run_id}", response_model=RunTrace)
def get_run(session_id: str, run_id: str, request: Request) -> RunTrace:
    """Return the full execution trace of one run."""
    _check_id(session_id, "Session")
    _check_id(run_id, "Run")
    trace = _services(request).storage.get_run(session_id, run_id)
    if trace is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return trace


@router.get("/charts/{filename}")
def chart(filename: str, request: Request) -> FileResponse:
    """Serve a chart PNG produced by the sandbox."""
    if not _CHART_NAME.match(filename):
        raise HTTPException(status_code=404, detail="Chart not found")
    path = _services(request).chart_dir / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Chart not found")
    return FileResponse(path, media_type="image/png")
