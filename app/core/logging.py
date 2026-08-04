"""Logging configuration module.

Sets up structured logging with configurable level and format.
"""

import logging
import sys
from typing import Optional

from app.core.config import get_settings


def setup_logging(level: Optional[str] = None) -> logging.Logger:
    """Configure and return the application root logger.

    Args:
        level: Optional override for log level. Defaults to settings.

    Returns:
        Configured root logger instance.
    """
    settings = get_settings()
    log_level = level or settings.LOG_LEVEL

    # Configure root logger
    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format=settings.LOG_FORMAT,
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
        ],
        force=True,
    )

    # Suppress noisy third-party loggers
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    logging.getLogger("transformers").setLevel(logging.WARNING)
    logging.getLogger("torch").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.WARNING)

    logger = logging.getLogger(settings.APP_NAME)
    logger.info("Logging initialized at level: %s", log_level.upper())
    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a named logger instance.

    Args:
        name: Logger name, typically __name__ of the calling module.

    Returns:
        Named logger instance.
    """
    return logging.getLogger(name)
