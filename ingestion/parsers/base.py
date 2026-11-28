"""Base DocumentParser interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

from core.schemas.chunk import ParsedRecord


class DocumentParser(ABC):
    """Abstract contract for format-specific document parsers."""

    @abstractmethod
    def parse(self, file_path: str) -> list[ParsedRecord]:
        """Return ordered page/section records with text and metadata."""
