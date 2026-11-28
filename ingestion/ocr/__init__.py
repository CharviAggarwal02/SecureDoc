"""OCR adapter interfaces and router."""

from ingestion.ocr.base import OCREngine, OCRResult
from ingestion.ocr.router import EasyOCREngine, OCRRouter

__all__ = ["EasyOCREngine", "OCREngine", "OCRResult", "OCRRouter"]
