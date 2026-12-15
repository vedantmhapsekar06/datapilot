"""`python -m datapilot` starts the web app with host and port from config.yaml."""

from __future__ import annotations

import uvicorn

from datapilot.config import get_settings


def main() -> None:
    """Start Uvicorn with the app factory."""
    settings = get_settings()
    uvicorn.run(
        "datapilot.api.app:create_app",
        factory=True,
        host=settings.api.host,
        port=settings.api.port,
        log_level=settings.app.log_level.lower(),
    )


if __name__ == "__main__":
    main()
