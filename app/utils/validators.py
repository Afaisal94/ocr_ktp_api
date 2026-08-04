"""File validation utilities.

Validates uploaded files for type, size, and content integrity.
"""

import os
from typing import List

from fastapi import UploadFile

from app.core.config import get_settings
from app.core.exceptions import (
    BatchLimitExceededException,
    FileTooLargeException,
    InvalidFileException,
    UnsupportedFileTypeException,
)
from app.core.logging import get_logger

logger = get_logger(__name__)


def validate_file_extension(filename: str) -> str:
    """Validate the file has an allowed extension.

    Args:
        filename: Name of the uploaded file.

    Returns:
        The lowercase file extension.

    Raises:
        UnsupportedFileTypeException: If the extension is not allowed.
    """
    settings = get_settings()

    if not filename:
        raise InvalidFileException("Filename is empty")

    ext = os.path.splitext(filename)[1].lower()
    if ext not in settings.ALLOWED_EXTENSIONS:
        allowed = ", ".join(settings.ALLOWED_EXTENSIONS)
        raise UnsupportedFileTypeException(
            f"File type '{ext}' is not supported. Allowed: {allowed}"
        )

    logger.debug("File extension validated: %s", ext)
    return ext


def validate_content_type(content_type: str) -> None:
    """Validate the file has an image MIME type.

    Args:
        content_type: MIME type of the uploaded file.

    Raises:
        UnsupportedFileTypeException: If the content type is not an image.
    """
    allowed_types = {"image/jpeg", "image/png", "image/jpg"}
    if content_type not in allowed_types:
        raise UnsupportedFileTypeException(
            f"Content type '{content_type}' is not supported. Allowed: {', '.join(allowed_types)}"
        )


async def validate_file_size(file: UploadFile) -> bytes:
    """Read and validate the file size.

    Args:
        file: FastAPI UploadFile instance.

    Returns:
        File contents as bytes.

    Raises:
        FileTooLargeException: If the file exceeds the size limit.
        InvalidFileException: If the file is empty.
    """
    settings = get_settings()

    contents = await file.read()
    size = len(contents)

    if size == 0:
        raise InvalidFileException("Uploaded file is empty")

    if size > settings.max_file_size_bytes:
        raise FileTooLargeException(
            f"File size ({size / 1024 / 1024:.2f} MB) exceeds the "
            f"maximum allowed size ({settings.MAX_FILE_SIZE_MB} MB)"
        )

    logger.debug("File size validated: %.2f KB", size / 1024)
    return contents


async def validate_upload_file(file: UploadFile) -> bytes:
    """Run all validations on an uploaded file.

    Args:
        file: FastAPI UploadFile instance.

    Returns:
        Validated file contents as bytes.

    Raises:
        InvalidFileException: If the file is invalid.
        UnsupportedFileTypeException: If the file type is not supported.
        FileTooLargeException: If the file exceeds the size limit.
    """
    # Validate filename and extension
    validate_file_extension(file.filename or "")

    # Validate content type
    if file.content_type:
        validate_content_type(file.content_type)

    # Validate size and read contents
    contents = await validate_file_size(file)

    logger.info("File validated: name=%s, size=%.2f KB", file.filename, len(contents) / 1024)
    return contents


def validate_batch_size(files: List[UploadFile]) -> None:
    """Validate the number of files in a batch upload.

    Args:
        files: List of uploaded files.

    Raises:
        BatchLimitExceededException: If batch size exceeds the limit.
        InvalidFileException: If no files are provided.
    """
    settings = get_settings()

    if not files:
        raise InvalidFileException("No files provided")

    if len(files) > settings.MAX_BATCH_SIZE:
        raise BatchLimitExceededException(
            f"Batch size ({len(files)}) exceeds the maximum allowed ({settings.MAX_BATCH_SIZE})"
        )

    logger.debug("Batch size validated: %d files", len(files))
