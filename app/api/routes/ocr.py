"""OCR KTP API routes.

Endpoints for single, batch, and benchmark KTP OCR extraction.
"""

from typing import List

from fastapi import APIRouter, Depends, File, UploadFile

from app.core.logging import get_logger
from app.dependencies.deps import get_ocr_service_dep
from app.schemas.ktp import (
    BatchItemResult,
    BatchOCRResponse,
    BenchmarkResponse,
    OCRResponse,
)
from app.services.ocr_service import OCRService
from app.utils.validators import validate_batch_size, validate_upload_file

logger = get_logger(__name__)

router = APIRouter(prefix="/ocr", tags=["OCR"])


@router.post(
    "/ktp",
    response_model=OCRResponse,
    summary="Extract KTP Data",
    description=(
        "Upload a single KTP image (JPG, JPEG, PNG) to extract structured data. "
        "The image will be preprocessed and analyzed using a Donut transformer model."
    ),
    responses={
        200: {"description": "Extraction successful"},
        400: {"description": "Invalid file"},
        413: {"description": "File too large"},
        415: {"description": "Unsupported file type"},
        422: {"description": "Image processing failed"},
        500: {"description": "OCR processing failed"},
        503: {"description": "Model not loaded"},
    },
)
async def extract_ktp(
    file: UploadFile = File(..., description="Image KTP (JPG/JPEG/PNG)"),
    ocr_service: OCRService = Depends(get_ocr_service_dep),
) -> OCRResponse:
    """Extract structured data from a single KTP image."""
    logger.info("Received KTP extraction request: %s", file.filename)

    # Validate file
    contents = await validate_upload_file(file)

    # Run OCR
    ktp_data, processing_time = await ocr_service.extract_ktp(contents)

    return OCRResponse(
        success=True,
        data=ktp_data,
        processing_time_ms=round(processing_time, 2),
        message="KTP data extracted successfully",
    )


@router.post(
    "/ktp/batch",
    response_model=BatchOCRResponse,
    summary="Batch Extract KTP Data",
    description=(
        "Upload multiple KTP images for batch OCR extraction. "
        "Each image is processed independently with individual status reporting."
    ),
    responses={
        200: {"description": "Batch processing complete"},
        400: {"description": "Invalid files or batch size exceeded"},
    },
)
async def extract_ktp_batch(
    files: List[UploadFile] = File(..., description="Multiple KTP images (JPG/JPEG/PNG)"),
    ocr_service: OCRService = Depends(get_ocr_service_dep),
) -> BatchOCRResponse:
    """Extract structured data from multiple KTP images."""
    logger.info("Received batch KTP extraction request: %d files", len(files))

    # Validate batch size
    validate_batch_size(files)

    results: List[BatchItemResult] = []
    total_success = 0
    total_failed = 0
    total_time = 0.0

    for file in files:
        filename = file.filename or "unknown"
        try:
            # Validate individual file
            contents = await validate_upload_file(file)

            # Run OCR
            ktp_data, processing_time = await ocr_service.extract_ktp(contents)

            results.append(
                BatchItemResult(
                    filename=filename,
                    success=True,
                    data=ktp_data,
                    processing_time_ms=round(processing_time, 2),
                )
            )
            total_success += 1
            total_time += processing_time

        except Exception as e:
            logger.warning("Batch item failed: %s — %s", filename, str(e))
            results.append(
                BatchItemResult(
                    filename=filename,
                    success=False,
                    error=str(e),
                )
            )
            total_failed += 1

    return BatchOCRResponse(
        success=total_failed == 0,
        total_files=len(files),
        successful=total_success,
        failed=total_failed,
        total_processing_time_ms=round(total_time, 2),
        results=results,
    )


@router.post(
    "/ktp/benchmark",
    response_model=BenchmarkResponse,
    summary="Benchmark KTP Extraction",
    description=(
        "Upload a KTP image and get detailed timing benchmarks for each "
        "processing stage: loading, preprocessing, inference, and parsing."
    ),
)
async def benchmark_ktp(
    file: UploadFile = File(..., description="Image KTP (JPG/JPEG/PNG)"),
    ocr_service: OCRService = Depends(get_ocr_service_dep),
) -> BenchmarkResponse:
    """Benchmark KTP OCR extraction with detailed timing."""
    logger.info("Received benchmark request: %s", file.filename)

    # Validate file
    contents = await validate_upload_file(file)

    # Run benchmark
    result = await ocr_service.benchmark_extract(contents)

    return BenchmarkResponse(
        success=True,
        data=result["ktp_data"],
        benchmark=result["benchmarks"],
    )
