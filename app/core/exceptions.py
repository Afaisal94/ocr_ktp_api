"""Custom exception classes for the application."""

from typing import Any, Dict, Optional


class OCRBaseException(Exception):
    """Base exception for all OCR-related errors."""

    def __init__(
        self,
        message: str = "An error occurred",
        status_code: int = 500,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.message = message
        self.status_code = status_code
        self.details = details or {}
        super().__init__(self.message)


class ModelNotLoadedException(OCRBaseException):
    """Raised when the ML model is not loaded or unavailable."""

    def __init__(self, message: str = "OCR model is not loaded or unavailable") -> None:
        super().__init__(message=message, status_code=503)


class InvalidFileException(OCRBaseException):
    """Raised when an uploaded file is invalid."""

    def __init__(self, message: str = "Invalid file uploaded") -> None:
        super().__init__(message=message, status_code=400)


class FileTooLargeException(OCRBaseException):
    """Raised when an uploaded file exceeds the size limit."""

    def __init__(self, message: str = "File size exceeds the allowed limit") -> None:
        super().__init__(message=message, status_code=413)


class UnsupportedFileTypeException(OCRBaseException):
    """Raised when the file type is not supported."""

    def __init__(self, message: str = "Unsupported file type") -> None:
        super().__init__(message=message, status_code=415)


class ImageProcessingException(OCRBaseException):
    """Raised when image preprocessing fails."""

    def __init__(self, message: str = "Failed to process the image") -> None:
        super().__init__(message=message, status_code=422)


class OCRProcessingException(OCRBaseException):
    """Raised when OCR inference fails."""

    def __init__(self, message: str = "OCR processing failed") -> None:
        super().__init__(message=message, status_code=500)


class BatchLimitExceededException(OCRBaseException):
    """Raised when batch upload exceeds the maximum allowed count."""

    def __init__(self, message: str = "Batch size exceeds the allowed limit") -> None:
        super().__init__(message=message, status_code=400)
