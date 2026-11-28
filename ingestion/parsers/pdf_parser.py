"""PyMuPDF-backed PDF parser with page preservation and selective OCR routing."""

from __future__ import annotations

import re

from config.logging import get_logger
from core.exceptions import OCRError, ParsingError
from core.schemas.chunk import ParsedRecord, SourceType
from ingestion.ocr.router import OCRRouter
from ingestion.parsers.base import DocumentParser

logger = get_logger("ingestion.parsers.pdf")

_HEADING_LINE_RE = re.compile(r"^(?:[0-9]+(?:\.[0-9]+)*\.?\s+[A-Z].{2,80}|[A-Z][A-Z0-9 \-/&]{3,60})$")


def _detect_page_heading(text: str) -> str | None:
    """Heuristically extract the first plausible section heading on a page."""
    for raw_line in text.splitlines()[:12]:
        line = raw_line.strip()
        if not line or len(line) > 90:
            continue
        if _HEADING_LINE_RE.match(line):
            return line
    return None


class PDFParser(DocumentParser):
    """Extract text page by page from PDFs, routing low-text pages to OCR."""

    def __init__(
        self,
        *,
        ocr_router: OCRRouter | None = None,
        min_text_chars_for_native: int = 40,
        ocr_dpi: int = 200,
    ) -> None:
        self.ocr_router = ocr_router
        self.min_text_chars_for_native = min_text_chars_for_native
        self.ocr_dpi = ocr_dpi

    def parse(self, file_path: str) -> list[ParsedRecord]:
        try:
            import pymupdf
        except ImportError as exc:
            raise ParsingError("PyMuPDF (pymupdf) is required to parse PDF files.") from exc

        records: list[ParsedRecord] = []
        current_section: str | None = None
        ocr_failures: list[str] = []

        try:
            with pymupdf.open(file_path) as doc:
                if doc.needs_pass:
                    raise ParsingError(
                        "Password-protected PDF cannot be parsed.",
                        user_message="Password-protected PDFs are not supported.",
                    )

                for page_idx in range(doc.page_count):
                    page_number = page_idx + 1
                    page = doc.load_page(page_idx)
                    native_text = (page.get_text("text") or "").strip()

                    if len(native_text) >= self.min_text_chars_for_native:
                        heading = _detect_page_heading(native_text)
                        if heading:
                            current_section = heading
                        records.append(
                            ParsedRecord(
                                text=native_text,
                                page_number=page_number,
                                section_title=current_section,
                                source_type=SourceType.TEXT,
                            )
                        )
                        continue

                    # Low-text / scanned page -> route to OCR if configured
                    if self.ocr_router is not None and self.ocr_router.enabled:
                        try:
                            pix = page.get_pixmap(dpi=self.ocr_dpi)
                            ocr_res = self.ocr_router.process_image(pix.tobytes("png"))
                            combined = "\n".join(
                                part for part in (native_text, ocr_res.text.strip()) if part
                            ).strip()
                            if combined:
                                heading = _detect_page_heading(combined)
                                if heading:
                                    current_section = heading
                                records.append(
                                    ParsedRecord(
                                        text=combined,
                                        page_number=page_number,
                                        section_title=current_section,
                                        source_type=SourceType.OCR,
                                        ocr_confidence=ocr_res.confidence,
                                        warnings=list(ocr_res.warnings),
                                    )
                                )
                            else:
                                ocr_failures.append(f"Page {page_number}: OCR returned empty text")
                        except OCRError as exc:
                            logger.warning("OCR failed on page %d: %s", page_number, exc)
                            ocr_failures.append(f"Page {page_number}: {exc}")
                            if native_text:
                                records.append(
                                    ParsedRecord(
                                        text=native_text,
                                        page_number=page_number,
                                        section_title=current_section,
                                        source_type=SourceType.TEXT,
                                        warnings=[f"OCR failed on low-text page: {exc}"],
                                    )
                                )
                    elif native_text:
                        records.append(
                            ParsedRecord(
                                text=native_text,
                                page_number=page_number,
                                section_title=current_section,
                                source_type=SourceType.TEXT,
                                warnings=["Low-text page extracted without OCR."],
                            )
                        )
        except ParsingError:
            raise
        except Exception as exc:
            raise ParsingError(f"Failed to parse PDF '{file_path}': {exc}") from exc

        if not records:
            detail = "; ".join(ocr_failures) if ocr_failures else "No extractable text found."
            raise ParsingError(
                f"PDF produced no extractable content ({detail}).",
                user_message="No readable text could be extracted from this PDF.",
            )

        return records
