"""Abstract interface for OCR engines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class OCRResult:
    """Normalized OCR extraction outcome."""

    text: str
    confidence: float | None = None
    engine_name: str = ""
    warnings: list[str] = field(default_factory=list)


class OCREngine(ABC):
    """Pluggable OCR engine contract."""

    name: str = "base"

    @abstractmethod
    def extract_text(self, image_bytes: bytes) -> OCRResult:
        """Extract text and confidence score from an image payload."""
