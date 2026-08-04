"""OCR Service Layer.

Business logic for KTP OCR extraction using the Donut model.
Decouples inference logic from API routes.
"""

import re
import time
from typing import Any, Dict, Optional

import torch
from PIL import Image

from app.core.config import get_settings
from app.core.exceptions import OCRProcessingException
from app.core.logging import get_logger
from app.models.model_manager import get_model_manager
from app.schemas.ktp import KTPData
from app.utils.image_processing import load_image_from_bytes, preprocess_image

logger = get_logger(__name__)


class OCRService:
    """Service for performing OCR on KTP images.

    Encapsulates the full pipeline: load image → preprocess → infer → parse.
    """

    def __init__(self) -> None:
        self._model_manager = get_model_manager()

    def _run_inference(self, image: Image.Image) -> str:
        """Run the Donut model inference on a preprocessed image.

        Args:
            image: Preprocessed PIL Image in RGB mode.

        Returns:
            Raw generated text from the model.

        Raises:
            OCRProcessingException: If inference fails.
        """
        settings = get_settings()
        manager = self._model_manager

        try:
            # Prepare pixel values via the processor
            pixel_values = manager.processor(
                images=image,
                return_tensors="pt",
            ).pixel_values.to(manager.device)

            # Prepare the task prompt for Donut
            task_prompt = "<s_id>"
            decoder_input_ids = manager.processor.tokenizer(
                task_prompt, add_special_tokens=False, return_tensors="pt"
            ).input_ids.to(manager.device)

            # Generate tokens from the image
            with torch.no_grad():
                outputs = manager.model.generate(
                    pixel_values,
                    decoder_input_ids=decoder_input_ids,
                    max_length=settings.MODEL_MAX_LENGTH,
                    pad_token_id=manager.processor.tokenizer.pad_token_id,
                    eos_token_id=manager.processor.tokenizer.eos_token_id,
                    use_cache=True,
                    bad_words_ids=[[manager.processor.tokenizer.unk_token_id]],
                    return_dict_in_generate=True,
                )

            # Decode generated tokens to text (keep special tokens to retain XML tags)
            generated_text = manager.processor.batch_decode(
                outputs.sequences, skip_special_tokens=False
            )[0]
            
            # Clean up generation artifacts
            if manager.processor.tokenizer.eos_token:
                generated_text = generated_text.replace(manager.processor.tokenizer.eos_token, "")
            if manager.processor.tokenizer.pad_token:
                generated_text = generated_text.replace(manager.processor.tokenizer.pad_token, "")
            generated_text = generated_text.replace(task_prompt, "")

            logger.debug("Raw model output: %s", generated_text[:200])
            return generated_text

        except Exception as e:
            logger.error("Model inference failed: %s", str(e))
            raise OCRProcessingException(f"Inference failed: {str(e)}")

    def _parse_ktp_fields(self, raw_text: str) -> KTPData:
        """Parse structured KTP fields from raw model output.

        Attempts JSON-like token parsing first, then falls back
        to regex-based extraction.

        Args:
            raw_text: Raw text output from the model.

        Returns:
            Parsed KTPData schema.
        """
        logger.debug("Parsing raw text: %s", raw_text[:300])

        # Try token-based parsing (Donut outputs structured tokens)
        data = self._parse_from_tokens(raw_text)

        # Fallback to regex if token parsing yields insufficient results
        filled_fields = sum(1 for v in data.values() if v)
        if filled_fields < 3:
            logger.info("Token parsing found %d fields, trying regex fallback", filled_fields)
            regex_data = self._parse_with_regex(raw_text)
            # Merge: prefer token data where available
            for key, value in regex_data.items():
                if not data.get(key) and value:
                    data[key] = value

        return KTPData(**data)

    def _parse_from_tokens(self, raw_text: str) -> Dict[str, Optional[str]]:
        """Parse KTP data from Donut's structured token output.

        The model often outputs data in <key>value</key> format.

        Args:
            raw_text: Raw model output text.

        Returns:
            Dictionary of extracted field values.
        """
        field_mappings = {
            "nik": ["s_nomor_identitas", "nik", "NIK"],
            "nama": ["s_nama_lengkap", "nama", "name", "NAMA"],
            "tempat_lahir": ["s_tempat_lahir", "tempat_lahir", "tempat lahir", "tempat", "TEMPAT LAHIR"],
            "tanggal_lahir": ["s_tanggal_lahir", "tanggal_lahir", "tanggal lahir", "tanggal", "TANGGAL LAHIR", "tgl_lahir"],
            "jenis_kelamin": ["s_jenis_kelamin", "jenis_kelamin", "jenis kelamin", "gender", "JENIS KELAMIN", "jk"],
            "alamat": ["s_alamat", "alamat", "address", "ALAMAT"],
            "rt_rw": ["s_rt_rw", "rt_rw", "rt/rw", "RT/RW", "rtrw"],
            "kelurahan": ["s_kelurahan_desa", "kelurahan", "kel", "KELURAHAN", "kel_desa", "kel/desa"],
            "kecamatan": ["s_kecamatan", "kecamatan", "kec", "KECAMATAN"],
            "agama": ["s_agama", "agama", "religion", "AGAMA"],
            "status_perkawinan": ["s_status_perkawinan", "status_perkawinan", "status perkawinan", "status", "STATUS PERKAWINAN"],
            "pekerjaan": ["s_pekerjaan", "pekerjaan", "job", "PEKERJAAN"],
            "kewarganegaraan": ["s_kewarganegaraan", "kewarganegaraan", "nationality", "KEWARGANEGARAAN", "warga_negara"],
        }

        result: Dict[str, Optional[str]] = {}

        for field, aliases in field_mappings.items():
            value = None
            for alias in aliases:
                # Try XML-like token format: <alias>value</alias>
                pattern = rf"<{re.escape(alias)}>(.*?)</{re.escape(alias)}>"
                match = re.search(pattern, raw_text, re.IGNORECASE)
                if match:
                    value = match.group(1).strip()
                    break

                # Try key:value or key=value format
                pattern = rf"{re.escape(alias)}\s*[:=]\s*(.+?)(?:\n|$|;|,\s*(?:\w+\s*[:=]))"
                match = re.search(pattern, raw_text, re.IGNORECASE)
                if match:
                    value = match.group(1).strip().rstrip(",;")
                    break

            result[field] = value if value else None

        return result

    def _parse_with_regex(self, raw_text: str) -> Dict[str, Optional[str]]:
        """Fallback regex parsing for unstructured model output.

        Args:
            raw_text: Raw model output text.

        Returns:
            Dictionary of extracted field values.
        """
        result: Dict[str, Optional[str]] = {}

        # NIK: 16-digit number
        nik_match = re.search(r"\b(\d{16})\b", raw_text)
        result["nik"] = nik_match.group(1) if nik_match else None

        # Tanggal lahir: DD-MM-YYYY or DD/MM/YYYY
        tgl_match = re.search(r"(\d{2}[-/]\d{2}[-/]\d{4})", raw_text)
        result["tanggal_lahir"] = tgl_match.group(1).replace("/", "-") if tgl_match else None

        # Nama: text after NIK and before next field indicator
        if nik_match:
            after_nik = raw_text[nik_match.end():]
            nama_match = re.search(r"\s*([A-Z][A-Z\s.'-]+?)(?:\s+(?:WNI|LAKI|PEREMPUAN|\d{2}[-/])|\n|$)", after_nik)
            result["nama"] = nama_match.group(1).strip() if nama_match else None

        # Tempat lahir: City name before date
        if tgl_match:
            before_date = raw_text[:tgl_match.start()]
            tempat_match = re.search(r"([A-Z][A-Z\s]+?)\s*,?\s*$", before_date)
            result["tempat_lahir"] = tempat_match.group(1).strip() if tempat_match else None

        # Jenis kelamin
        if re.search(r"LAKI[\s-]*LAKI", raw_text, re.IGNORECASE):
            result["jenis_kelamin"] = "LAKI-LAKI"
        elif re.search(r"PEREMPUAN", raw_text, re.IGNORECASE):
            result["jenis_kelamin"] = "PEREMPUAN"

        # Kewarganegaraan
        if re.search(r"\bWNI\b", raw_text, re.IGNORECASE):
            result["kewarganegaraan"] = "WNI"
        elif re.search(r"\bWNA\b", raw_text, re.IGNORECASE):
            result["kewarganegaraan"] = "WNA"

        # Agama
        agama_match = re.search(
            r"(ISLAM|KRISTEN|KATOLIK|HINDU|BUDDHA|KONGHUCU)",
            raw_text,
            re.IGNORECASE,
        )
        result["agama"] = agama_match.group(1).upper() if agama_match else None

        # Status perkawinan
        status_match = re.search(
            r"(BELUM KAWIN|KAWIN|CERAI HIDUP|CERAI MATI)",
            raw_text,
            re.IGNORECASE,
        )
        result["status_perkawinan"] = status_match.group(1).upper() if status_match else None

        # RT/RW
        rtrw_match = re.search(r"(\d{3}/\d{3})", raw_text)
        result["rt_rw"] = rtrw_match.group(1) if rtrw_match else None

        return result

    async def extract_ktp(self, image_bytes: bytes) -> tuple[KTPData, float]:
        """Full OCR pipeline: load → preprocess → infer → parse.

        Args:
            image_bytes: Raw image file bytes.

        Returns:
            Tuple of (parsed KTPData, processing_time_ms).

        Raises:
            OCRProcessingException: If any pipeline step fails.
        """
        start = time.perf_counter()

        try:
            # Load image
            image = load_image_from_bytes(image_bytes)

            # Preprocess
            preprocessed = preprocess_image(image)

            # Run inference
            raw_text = self._run_inference(preprocessed)

            # Parse structured data
            ktp_data = self._parse_ktp_fields(raw_text)

            elapsed_ms = (time.perf_counter() - start) * 1000
            logger.info("KTP extraction completed in %.2f ms", elapsed_ms)

            return ktp_data, elapsed_ms

        except OCRProcessingException:
            raise
        except Exception as e:
            elapsed_ms = (time.perf_counter() - start) * 1000
            logger.error("KTP extraction failed after %.2f ms: %s", elapsed_ms, str(e))
            raise OCRProcessingException(f"Extraction failed: {str(e)}")

    async def benchmark_extract(self, image_bytes: bytes) -> Dict[str, Any]:
        """Run OCR with detailed timing benchmarks.

        Args:
            image_bytes: Raw image file bytes.

        Returns:
            Dictionary with KTPData and detailed timing info.
        """
        benchmarks: Dict[str, float] = {}
        total_start = time.perf_counter()

        # Image loading
        t0 = time.perf_counter()
        image = load_image_from_bytes(image_bytes)
        benchmarks["image_loading_ms"] = (time.perf_counter() - t0) * 1000

        # Preprocessing
        t0 = time.perf_counter()
        preprocessed = preprocess_image(image)
        benchmarks["preprocessing_ms"] = (time.perf_counter() - t0) * 1000

        # Inference
        t0 = time.perf_counter()
        raw_text = self._run_inference(preprocessed)
        benchmarks["inference_ms"] = (time.perf_counter() - t0) * 1000

        # Parsing
        t0 = time.perf_counter()
        ktp_data = self._parse_ktp_fields(raw_text)
        benchmarks["parsing_ms"] = (time.perf_counter() - t0) * 1000

        benchmarks["total_ms"] = (time.perf_counter() - total_start) * 1000
        benchmarks["device"] = self._model_manager.device
        benchmarks["raw_text_length"] = len(raw_text)

        return {
            "ktp_data": ktp_data,
            "benchmarks": benchmarks,
        }


def get_ocr_service() -> OCRService:
    """Return a new OCRService instance.

    Returns:
        OCRService instance.
    """
    return OCRService()
