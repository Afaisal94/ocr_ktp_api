"""Image preprocessing utilities.

Provides resize, grayscale, threshold, and denoise operations
for improving OCR accuracy on KTP images.
"""

import io
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from app.core.config import get_settings
from app.core.exceptions import ImageProcessingException
from app.core.logging import get_logger

logger = get_logger(__name__)


def load_image_from_bytes(image_bytes: bytes) -> Image.Image:
    """Load a PIL Image from raw bytes.

    Args:
        image_bytes: Raw image file bytes.

    Returns:
        PIL Image in RGB mode.

    Raises:
        ImageProcessingException: If the image cannot be loaded.
    """
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        logger.debug("Image loaded: size=%s, mode=%s", image.size, image.mode)
        return image
    except Exception as e:
        logger.error("Failed to load image from bytes: %s", str(e))
        raise ImageProcessingException(f"Cannot load image: {str(e)}")


def resize_image(
    image: Image.Image,
    max_width: Optional[int] = None,
    max_height: Optional[int] = None,
) -> Image.Image:
    """Resize image while maintaining aspect ratio.

    Args:
        image: Input PIL Image.
        max_width: Maximum width. Defaults to settings value.
        max_height: Maximum height. Defaults to settings value.

    Returns:
        Resized PIL Image.
    """
    settings = get_settings()
    max_w = max_width or settings.IMAGE_MAX_WIDTH
    max_h = max_height or settings.IMAGE_MAX_HEIGHT

    original_size = image.size
    image.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)

    if image.size != original_size:
        logger.debug("Image resized: %s -> %s", original_size, image.size)

    return image


def to_grayscale(image: Image.Image) -> Image.Image:
    """Convert image to grayscale and back to RGB for model compatibility.

    Args:
        image: Input PIL Image.

    Returns:
        Grayscale image in RGB mode.
    """
    gray = image.convert("L")
    logger.debug("Image converted to grayscale")
    return gray.convert("RGB")


def apply_threshold(image: Image.Image, threshold: Optional[int] = None) -> Image.Image:
    """Apply binary threshold to enhance text contrast.

    Args:
        image: Input PIL Image.
        threshold: Threshold value (0-255). Defaults to settings value.

    Returns:
        Thresholded image in RGB mode.
    """
    settings = get_settings()
    thresh_val = threshold or settings.THRESHOLD_VALUE

    img_array = np.array(image.convert("L"))
    _, binary = cv2.threshold(img_array, thresh_val, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    logger.debug("Threshold applied with value=%d", thresh_val)
    return Image.fromarray(binary).convert("RGB")


def denoise_image(image: Image.Image, strength: Optional[int] = None) -> Image.Image:
    """Apply non-local means denoising to reduce image noise.

    Args:
        image: Input PIL Image.
        strength: Denoising filter strength. Defaults to settings value.

    Returns:
        Denoised image in RGB mode.
    """
    settings = get_settings()
    h = strength or settings.DENOISE_STRENGTH

    img_array = np.array(image)
    if len(img_array.shape) == 2 or img_array.shape[2] == 1:
        denoised = cv2.fastNlMeansDenoising(img_array, None, h, 7, 21)
    else:
        denoised = cv2.fastNlMeansDenoisingColored(img_array, None, h, h, 7, 21)

    logger.debug("Denoising applied with strength=%d", h)
    return Image.fromarray(denoised)


def preprocess_image(image: Image.Image) -> Image.Image:
    """Run the full preprocessing pipeline on an image.

    Pipeline:
        1. Resize to max dimensions
        2. Grayscale conversion (optional)
        3. Threshold binarization (optional)
        4. Denoising (optional)

    Args:
        image: Input PIL Image in RGB mode.

    Returns:
        Preprocessed PIL Image ready for OCR model.

    Raises:
        ImageProcessingException: If any preprocessing step fails.
    """
    settings = get_settings()

    try:
        # Step 1: Resize
        image = resize_image(image)

        # Step 2: Grayscale
        if settings.ENABLE_GRAYSCALE:
            image = to_grayscale(image)

        # Step 3: Threshold
        if settings.ENABLE_THRESHOLD:
            image = apply_threshold(image)

        # Step 4: Denoise
        if settings.ENABLE_DENOISE:
            image = denoise_image(image)

        # Ensure final output is RGB
        if image.mode != "RGB":
            image = image.convert("RGB")

        logger.info(
            "Preprocessing complete: final_size=%s, mode=%s",
            image.size,
            image.mode,
        )
        return image

    except ImageProcessingException:
        raise
    except Exception as e:
        logger.error("Preprocessing pipeline failed: %s", str(e))
        raise ImageProcessingException(f"Preprocessing failed: {str(e)}")
