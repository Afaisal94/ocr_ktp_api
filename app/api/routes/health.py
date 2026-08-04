"""Health check and root status routes."""

import time
from datetime import datetime, timezone

from fastapi import APIRouter, Depends

from app.dependencies.deps import get_model_manager_dep
from app.models.model_manager import ModelManager
from app.schemas.ktp import HealthResponse, StatusResponse
from app.core.config import get_settings

router = APIRouter(tags=["Status"])

# Track application start time
_start_time: float = time.time()


@router.get(
    "/",
    response_model=StatusResponse,
    summary="API Status",
    description="Returns basic API information and status.",
)
async def root() -> StatusResponse:
    """Root endpoint — returns API identity and navigation links."""
    settings = get_settings()
    return StatusResponse(
        app_name=settings.APP_NAME,
        version=settings.APP_VERSION,
        status="running",
        docs_url="/docs",
        health_url="/health",
    )


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health Check",
    description="Returns detailed health status including model readiness and device info.",
)
async def health_check(
    manager: ModelManager = Depends(get_model_manager_dep),
) -> HealthResponse:
    """Health check endpoint — reports model and system status."""
    return HealthResponse(
        status="healthy" if manager.is_loaded else "unhealthy",
        model_loaded=manager.is_loaded,
        device=manager.device,
        gpu_available=manager.gpu_available,
        uptime_seconds=round(time.time() - _start_time, 2),
        timestamp=datetime.now(timezone.utc),
    )
