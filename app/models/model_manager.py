"""ML Model Manager.

Handles loading, caching, and lifecycle of the HuggingFace
Donut OCR model with GPU/CPU fallback support.
"""

import time
from typing import Optional, Tuple

import torch
from transformers import DonutProcessor, VisionEncoderDecoderModel

from app.core.config import get_settings
from app.core.exceptions import ModelNotLoadedException
from app.core.logging import get_logger

logger = get_logger(__name__)


class ModelManager:
    """Singleton manager for the OCR model and processor.

    Handles model loading, device selection, and provides
    a clean interface for inference.
    """

    _instance: Optional["ModelManager"] = None
    _initialized: bool = False

    def __new__(cls) -> "ModelManager":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self) -> None:
        if self._initialized:
            return
        self._model: Optional[VisionEncoderDecoderModel] = None
        self._processor: Optional[DonutProcessor] = None
        self._device: str = "cpu"
        self._model_loaded: bool = False
        self._load_time: Optional[float] = None
        self._initialized = True

    @property
    def model(self) -> VisionEncoderDecoderModel:
        """Return the loaded model or raise if unavailable."""
        if self._model is None:
            raise ModelNotLoadedException()
        return self._model

    @property
    def processor(self) -> DonutProcessor:
        """Return the loaded processor or raise if unavailable."""
        if self._processor is None:
            raise ModelNotLoadedException()
        return self._processor

    @property
    def device(self) -> str:
        """Return the current computation device."""
        return self._device

    @property
    def is_loaded(self) -> bool:
        """Check if the model is loaded and ready."""
        return self._model_loaded

    @property
    def gpu_available(self) -> bool:
        """Check if CUDA GPU is available."""
        return torch.cuda.is_available()

    @property
    def load_time(self) -> Optional[float]:
        """Return model load time in seconds."""
        return self._load_time

    def _select_device(self) -> str:
        """Select the best available device (GPU preferred).

        Returns:
            Device string ('cuda' or 'cpu').
        """
        settings = get_settings()

        if settings.USE_GPU and torch.cuda.is_available():
            device = "cuda"
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_mem / (1024**3)
            logger.info(
                "GPU detected: %s (%.1f GB VRAM) — using CUDA",
                gpu_name,
                gpu_memory,
            )
        else:
            device = "cpu"
            if settings.USE_GPU:
                logger.warning("GPU requested but not available — falling back to CPU")
            else:
                logger.info("GPU disabled in settings — using CPU")

        return device

    def load_model(self) -> None:
        """Load the OCR model and processor from HuggingFace.

        Downloads the model if not cached, moves it to the
        appropriate device, and sets it to eval mode.
        """
        settings = get_settings()
        start_time = time.time()

        logger.info("Loading model: %s", settings.MODEL_NAME)

        try:
            # Select device
            self._device = self._select_device()

            # Load processor
            logger.info("Loading processor...")
            self._processor = DonutProcessor.from_pretrained(
                settings.MODEL_NAME,
                cache_dir=settings.MODEL_CACHE_DIR,
            )

            # Load model
            logger.info("Loading model weights...")
            self._model = VisionEncoderDecoderModel.from_pretrained(
                settings.MODEL_NAME,
                cache_dir=settings.MODEL_CACHE_DIR,
            )

            # Move to device and set eval mode
            self._model.to(self._device)
            self._model.eval()

            self._model_loaded = True
            self._load_time = time.time() - start_time

            logger.info(
                "Model loaded successfully on '%s' in %.2f seconds",
                self._device,
                self._load_time,
            )

        except Exception as e:
            self._model_loaded = False
            self._load_time = time.time() - start_time
            logger.error("Failed to load model: %s", str(e))
            raise ModelNotLoadedException(f"Failed to load model: {str(e)}")

    def unload_model(self) -> None:
        """Unload the model and free resources."""
        if self._model is not None:
            del self._model
            self._model = None

        if self._processor is not None:
            del self._processor
            self._processor = None

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        self._model_loaded = False
        logger.info("Model unloaded and resources freed")


def get_model_manager() -> ModelManager:
    """Return the singleton ModelManager instance.

    Returns:
        ModelManager singleton.
    """
    return ModelManager()
