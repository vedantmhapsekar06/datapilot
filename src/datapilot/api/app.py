"""FastAPI application factory.

Run with:  uvicorn datapilot.api.app:create_app --factory
"""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from datapilot import DataPilotError, __version__
from datapilot.api.routes import router
from datapilot.config import Settings, get_settings, setup_logging
from datapilot.pipeline import Services, build_services

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None, services: Services | None = None) -> FastAPI:
    """Build the app. Tests pass `services` with a fake LLM; production builds from config."""
    settings = settings or (services.settings if services else get_settings())
    setup_logging(settings.app.log_level)
    services = services or build_services(settings)

    app = FastAPI(
        title="DataPilot",
        version=__version__,
        description="Verified answers to plain-English questions about a spreadsheet.",
    )
    app.state.services = services
    app.include_router(router)

    @app.exception_handler(DataPilotError)
    async def _datapilot_error(_: Request, exc: DataPilotError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(Exception)
    async def _unexpected(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error: %s", exc)
        return JSONResponse(status_code=500, content={"detail": "Internal server error."})

    web_dir = settings.resolve(settings.api.web_dir)
    if web_dir.is_dir():
        app.mount("/", StaticFiles(directory=web_dir, html=True), name="web")
    else:
        logger.warning("Web UI folder not found at %s; serving the API only", web_dir)
    return app
