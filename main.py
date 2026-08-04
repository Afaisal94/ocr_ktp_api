"""Application entry point.

Starts the uvicorn server with configuration from environment.
"""

import uvicorn

from app.core.config import get_settings


def main() -> None:
    """Launch the application with uvicorn."""
    settings = get_settings()

    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        workers=settings.WORKERS,
        reload=settings.RELOAD,
        log_level=settings.LOG_LEVEL.lower(),
        access_log=True,
    )


if __name__ == "__main__":
    main()
