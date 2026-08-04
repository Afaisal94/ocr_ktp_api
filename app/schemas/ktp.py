"""Pydantic schemas for KTP OCR data structures."""

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# ── KTP Data ─────────────────────────────────────────────────────


class KTPData(BaseModel):
    """Structured data extracted from an Indonesian KTP."""

    nik: Optional[str] = Field(None, description="Nomor Induk Kependudukan (16 digit)")
    nama: Optional[str] = Field(None, description="Nama lengkap pemegang KTP")
    tempat_lahir: Optional[str] = Field(None, description="Tempat lahir")
    tanggal_lahir: Optional[str] = Field(None, description="Tanggal lahir (DD-MM-YYYY)")
    jenis_kelamin: Optional[str] = Field(None, description="Jenis kelamin (LAKI-LAKI / PEREMPUAN)")
    alamat: Optional[str] = Field(None, description="Alamat lengkap")
    rt_rw: Optional[str] = Field(None, description="RT/RW")
    kelurahan: Optional[str] = Field(None, description="Kelurahan/Desa")
    kecamatan: Optional[str] = Field(None, description="Kecamatan")
    agama: Optional[str] = Field(None, description="Agama")
    status_perkawinan: Optional[str] = Field(None, description="Status perkawinan")
    pekerjaan: Optional[str] = Field(None, description="Pekerjaan")
    kewarganegaraan: Optional[str] = Field(None, description="Kewarganegaraan")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "nik": "3273012345670001",
                    "nama": "BUDI SANTOSO",
                    "tempat_lahir": "BANDUNG",
                    "tanggal_lahir": "01-01-1990",
                    "jenis_kelamin": "LAKI-LAKI",
                    "alamat": "Jl. Merdeka No. 17",
                    "rt_rw": "001/002",
                    "kelurahan": "SUKAJADI",
                    "kecamatan": "CICENDO",
                    "agama": "ISLAM",
                    "status_perkawinan": "BELUM KAWIN",
                    "pekerjaan": "PROGRAMMER",
                    "kewarganegaraan": "WNI",
                }
            ]
        }
    }


# ── API Responses ────────────────────────────────────────────────


class OCRResponse(BaseModel):
    """Standard response for single KTP OCR extraction."""

    success: bool = Field(..., description="Apakah proses berhasil")
    data: Optional[KTPData] = Field(None, description="Data hasil ekstraksi KTP")
    processing_time_ms: Optional[float] = Field(None, description="Waktu pemrosesan dalam milidetik")
    message: Optional[str] = Field(None, description="Pesan tambahan")


class BatchItemResult(BaseModel):
    """Result for a single image in a batch OCR request."""

    filename: str = Field(..., description="Nama file gambar")
    success: bool = Field(..., description="Apakah proses berhasil untuk file ini")
    data: Optional[KTPData] = Field(None, description="Data hasil ekstraksi KTP")
    processing_time_ms: Optional[float] = Field(None, description="Waktu pemrosesan dalam milidetik")
    error: Optional[str] = Field(None, description="Pesan error jika gagal")


class BatchOCRResponse(BaseModel):
    """Response for batch KTP OCR extraction."""

    success: bool = Field(..., description="Apakah keseluruhan batch berhasil")
    total_files: int = Field(..., description="Jumlah total file yang diproses")
    successful: int = Field(..., description="Jumlah file berhasil diproses")
    failed: int = Field(..., description="Jumlah file gagal diproses")
    total_processing_time_ms: float = Field(..., description="Total waktu pemrosesan dalam milidetik")
    results: List[BatchItemResult] = Field(..., description="Hasil per file")


class HealthResponse(BaseModel):
    """Health check response schema."""

    status: str = Field(..., description="Status API (healthy / unhealthy)")
    model_loaded: bool = Field(..., description="Apakah model sudah dimuat")
    device: str = Field(..., description="Perangkat yang digunakan (cuda / cpu)")
    gpu_available: bool = Field(..., description="Apakah GPU tersedia")
    uptime_seconds: float = Field(..., description="Uptime API dalam detik")
    timestamp: datetime = Field(..., description="Timestamp saat ini")


class StatusResponse(BaseModel):
    """Root status response schema."""

    app_name: str = Field(..., description="Nama aplikasi")
    version: str = Field(..., description="Versi aplikasi")
    status: str = Field(..., description="Status aplikasi")
    docs_url: str = Field(..., description="URL dokumentasi Swagger")
    health_url: str = Field(..., description="URL health check")


class ErrorResponse(BaseModel):
    """Standard error response schema."""

    success: bool = Field(default=False, description="Selalu false untuk error")
    error: str = Field(..., description="Pesan error")
    details: Optional[Dict[str, Any]] = Field(None, description="Detail error tambahan")


class BenchmarkResponse(BaseModel):
    """Benchmark response schema."""

    success: bool = Field(..., description="Apakah benchmark berhasil")
    data: Optional[KTPData] = Field(None, description="Data hasil ekstraksi")
    benchmark: Dict[str, Any] = Field(..., description="Detail benchmark")
