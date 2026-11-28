"""OCR engine implementations and routing logic."""

from __future__ import annotations

import io
from typing import Sequence

from config.logging import get_logger
from core.exceptions import OCRError
from ingestion.ocr.base import OCREngine, OCRResult

logger = get_logger("ingestion.ocr")


class EasyOCREngine(OCREngine):
    """EasyOCR-backed adapter with lazy reader initialization."""

    name = "easyocr"

    def __init__(self, languages: Sequence[str] = ("en",), gpu: bool = False) -> None:
        self.languages = list(languages)
        self.gpu = gpu
        self._reader = None

    def _get_reader(self):
        if self._reader is None:
            try:
                import easyocr
            except ImportError as exc:
                raise OCRError("easyocr is not installed in the current environment.") from exc
            self._reader = easyocr.Reader(self.languages, gpu=self.gpu, verbose=False)
        return self._reader

    def extract_text(self, image_bytes: bytes) -> OCRResult:
        try:
            import numpy as np
            from PIL import Image

            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            arr = np.array(image)
            reader = self._get_reader()
            results = reader.readtext(arr, detail=1)
        except OCRError:
            raise
        except Exception as exc:
            raise OCRError(f"EasyOCR failed to process image: {exc}") from exc

        if not results:
            return OCRResult(
                text="",
                confidence=0.0,
                engine_name=self.name,
                warnings=["OCR detected no readable text on page."],
            )

        lines: list[str] = []
        confidences: list[float] = []
        for _bbox, text, conf in results:
            cleaned = str(text).strip()
            if cleaned:
                lines.append(cleaned)
                confidences.append(float(conf))

        avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
        return OCRResult(
            text="\n".join(lines),
            confidence=round(avg_conf, 4),
            engine_name=self.name,
        )


class OCRRouter:
    """Routes scanned pages to configured OCR engines with explicit error handling."""

    def __init__(self, engine: OCREngine | None = None, enabled: bool = True) -> None:
        self.enabled = enabled
        self.engine = engine or EasyOCREngine()

    def process_image(self, image_bytes: bytes) -> OCRResult:
        if not self.enabled:
            raise OCRError("OCR is disabled by configuration; scanned page cannot be extracted.")
        result = self.engine.extract_text(image_bytes)
        logger.debug(
            "OCR extracted %d chars using %s (confidence=%s)",
            len(result.text),
            result.engine_name,
            result.confidence,
        )
        return result
