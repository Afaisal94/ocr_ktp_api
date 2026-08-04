"""Dependency injection for FastAPI routes."""

from app.models.model_manager import ModelManager, get_model_manager
from app.services.ocr_service import OCRService, get_ocr_service


async def get_ocr_service_dep() -> OCRService:
    """Dependency that provides an OCRService instance.

    Returns:
        OCRService instance for route handlers.
    """
    return get_ocr_service()


async def get_model_manager_dep() -> ModelManager:
    """Dependency that provides the ModelManager instance.

    Returns:
        ModelManager singleton for route handlers.
    """
    return get_model_manager()
