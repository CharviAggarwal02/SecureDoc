"""Plain-text and Markdown parser preserving section headings."""

from __future__ import annotations

import re
from pathlib import Path

from core.exceptions import ParsingError
from core.schemas.chunk import ParsedRecord, SourceType
from ingestion.parsers.base import DocumentParser

_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


class TextParser(DocumentParser):
    """Parse TXT and Markdown documents into section-aware ParsedRecords."""

    def parse(self, file_path: str) -> list[ParsedRecord]:
        path = Path(file_path)
        raw_bytes = path.read_bytes()
        text = self._decode(raw_bytes)
        if not text.strip():
            raise ParsingError("Document contains no readable text.")

        is_markdown = path.suffix.lower() in {".md", ".markdown"}
        if not is_markdown:
            return self._parse_plain_text(text)
        return self._parse_markdown(text)

    @staticmethod
    def _decode(raw_bytes: bytes) -> str:
        for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
            try:
                return raw_bytes.decode(encoding)
            except UnicodeDecodeError:
                continue
        raise ParsingError("Unable to decode text file with supported encodings.")

    @staticmethod
    def _parse_plain_text(text: str) -> list[ParsedRecord]:
        return [
            ParsedRecord(
                text=text.strip(),
                page_number=None,
                section_title=None,
                source_type=SourceType.TEXT,
            )
        ]

    @staticmethod
    def _parse_markdown(text: str) -> list[ParsedRecord]:
        records: list[ParsedRecord] = []
        current_section: str | None = None
        lines_buf: list[str] = []

        def flush() -> None:
            content = "\n".join(lines_buf).strip()
            if content:
                records.append(
                    ParsedRecord(
                        text=content,
                        page_number=None,
                        section_title=current_section,
                        source_type=SourceType.TEXT,
                    )
                )
            lines_buf.clear()

        for line in text.splitlines():
            match = _MD_HEADING_RE.match(line)
            if match:
                flush()
                current_section = match.group(2).strip()
                lines_buf.append(line)
            else:
                lines_buf.append(line)

        flush()
        return records
