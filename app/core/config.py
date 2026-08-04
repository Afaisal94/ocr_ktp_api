"""Application configuration module.

Loads settings from environment variables with sensible defaults.
Uses pydantic-settings for type-safe configuration management.
"""

from functools import lru_cache
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Application ──────────────────────────────────────────────
    APP_NAME: str = "OCR KTP API"
    APP_VERSION: str = "1.0.0"
    APP_DESCRIPTION: str = (
        "Production-ready REST API for Indonesian ID Card (KTP) OCR "
        "using HuggingFace Donut Transformer model."
    )
    DEBUG: bool = False

    # ── Server ───────────────────────────────────────────────────
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    WORKERS: int = 1
    RELOAD: bool = False

    # ── CORS ─────────────────────────────────────────────────────
    CORS_ORIGINS: List[str] = ["*"]
    CORS_ALLOW_CREDENTIALS: bool = True
    CORS_ALLOW_METHODS: List[str] = ["*"]
    CORS_ALLOW_HEADERS: List[str] = ["*"]

    # ── Model ────────────────────────────────────────────────────
    MODEL_NAME: str = "ikmalalfaozi/donut-base-finetuned-ktp-sim-passport-v3"
    MODEL_CACHE_DIR: str = "./model_cache"
    MODEL_MAX_LENGTH: int = 1024
    USE_GPU: bool = True

    # ── Upload ───────────────────────────────────────────────────
    MAX_FILE_SIZE_MB: int = 10
    ALLOWED_EXTENSIONS: List[str] = [".jpg", ".jpeg", ".png"]
    MAX_BATCH_SIZE: int = 10
    UPLOAD_DIR: str = "./uploads"

    # ── Image Preprocessing ──────────────────────────────────────
    IMAGE_MAX_WIDTH: int = 1920
    IMAGE_MAX_HEIGHT: int = 1080
    ENABLE_GRAYSCALE: bool = False
    ENABLE_THRESHOLD: bool = False
    ENABLE_DENOISE: bool = False
    THRESHOLD_VALUE: int = 128
    DENOISE_STRENGTH: int = 10

    # ── Logging ──────────────────────────────────────────────────
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "%(asctime)s | %(levelname)-8s | %(name)s:%(lineno)d - %(message)s"

    @property
    def max_file_size_bytes(self) -> int:
        """Return maximum file size in bytes."""
        return self.MAX_FILE_SIZE_MB * 1024 * 1024


@lru_cache()
def get_settings() -> Settings:
    """Return cached application settings singleton."""
    return Settings()
