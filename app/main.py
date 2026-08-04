"""FastAPI Application Factory.

Creates and configures the FastAPI application with all middleware,
exception handlers, routes, and startup/shutdown events.
"""

import time
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import health, ocr
from app.core.config import get_settings
from app.core.exceptions import OCRBaseException
from app.core.logging import get_logger, setup_logging
from app.models.model_manager import get_model_manager

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan manager.

    Handles model loading on startup and cleanup on shutdown.
    """
    # ── Startup ──────────────────────────────────────────────
    setup_logging()
    logger.info("=" * 60)
    logger.info("Starting %s v%s", get_settings().APP_NAME, get_settings().APP_VERSION)
    logger.info("=" * 60)

    # Load the ML model
    model_manager = get_model_manager()
    try:
        model_manager.load_model()
    except Exception as e:
        logger.error("Model loading failed during startup: %s", str(e))
        logger.warning("API will start but OCR endpoints will be unavailable")

    yield

    # ── Shutdown ─────────────────────────────────────────────
    logger.info("Shutting down application...")
    model_manager.unload_model()
    logger.info("Application shutdown complete")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application.

    Returns:
        Fully configured FastAPI instance.
    """
    settings = get_settings()

    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description=settings.APP_DESCRIPTION,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    # ── CORS Middleware ──────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=settings.CORS_ALLOW_CREDENTIALS,
        allow_methods=settings.CORS_ALLOW_METHODS,
        allow_headers=settings.CORS_ALLOW_HEADERS,
    )

    # ── Request Logging Middleware ───────────────────────────
    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        """Log every incoming request with timing."""
        start = time.perf_counter()
        response = await call_next(request)
        elapsed = (time.perf_counter() - start) * 1000
        logger.info(
            "%s %s — %d (%.2f ms)",
            request.method,
            request.url.path,
            response.status_code,
            elapsed,
        )
        return response

    # ── Exception Handlers ───────────────────────────────────
    @app.exception_handler(OCRBaseException)
    async def ocr_exception_handler(request: Request, exc: OCRBaseException):
        """Handle all custom OCR exceptions with a structured response."""
        logger.warning(
            "OCRBaseException [%d]: %s | details=%s",
            exc.status_code,
            exc.message,
            exc.details,
        )
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "success": False,
                "error": exc.message,
                "details": exc.details if exc.details else None,
            },
        )

    @app.exception_handler(Exception)
    async def general_exception_handler(request: Request, exc: Exception):
        """Catch-all handler for unexpected exceptions."""
        logger.error("Unhandled exception: %s", str(exc), exc_info=True)
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": "Internal server error",
                "details": str(exc) if settings.DEBUG else None,
            },
        )

    # ── Register Routes ──────────────────────────────────────
    app.include_router(health.router)
    app.include_router(ocr.router)

    return app


# Application instance
app = create_app()
