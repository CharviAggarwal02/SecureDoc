"""python-docx parser preserving heading hierarchy and ordered paragraphs/tables."""

from __future__ import annotations

from core.exceptions import ParsingError
from core.schemas.chunk import ParsedRecord, SourceType
from ingestion.parsers.base import DocumentParser


def _iter_block_items(doc):
    """Yield paragraphs and tables in exact document order."""
    from docx.oxml.table import CT_Tbl
    from docx.oxml.text.paragraph import CT_P
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    parent_elm = doc.element.body
    for child in parent_elm.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, doc)
        elif isinstance(child, CT_Tbl):
            yield Table(child, doc)


def _table_to_markdown(table) -> str:
    """Convert a python-docx Table into a clean Markdown table."""
    rows: list[list[str]] = []
    for row in table.rows:
        cells = [" ".join(cell.text.split()) for cell in row.cells]
        if any(cells):
            rows.append(cells)
    if not rows:
        return ""

    col_count = max(len(r) for r in rows)
    normalized = [r + [""] * (col_count - len(r)) for r in rows]
    header = "| " + " | ".join(normalized[0]) + " |"
    separator = "| " + " | ".join("---" for _ in range(col_count)) + " |"
    body = ["| " + " | ".join(r) + " |" for r in normalized[1:]]
    return "\n".join([header, separator, *body])


class DOCXParser(DocumentParser):
    """Extract ordered sections, paragraphs, and tables from DOCX files."""

    def parse(self, file_path: str) -> list[ParsedRecord]:
        try:
            import docx
            from docx.table import Table
            from docx.text.paragraph import Paragraph
        except ImportError as exc:
            raise ParsingError("python-docx is required to parse DOCX files.") from exc

        try:
            doc = docx.Document(file_path)
        except Exception as exc:
            raise ParsingError(f"Failed to open DOCX '{file_path}': {exc}") from exc

        records: list[ParsedRecord] = []
        current_section: str | None = None
        buffer: list[str] = []

        def flush_buffer() -> None:
            text = "\n\n".join(buffer).strip()
            if text:
                records.append(
                    ParsedRecord(
                        text=text,
                        page_number=None,
                        section_title=current_section,
                        source_type=SourceType.TEXT,
                    )
                )
            buffer.clear()

        for block in _iter_block_items(doc):
            if isinstance(block, Paragraph):
                text = block.text.strip()
                if not text:
                    continue
                style_name = (block.style.name or "").lower() if block.style else ""
                if style_name.startswith("heading") or style_name == "title":
                    flush_buffer()
                    current_section = text
                    buffer.append(text)
                else:
                    buffer.append(text)
            elif isinstance(block, Table):
                md_table = _table_to_markdown(block)
                if md_table:
                    flush_buffer()
                    records.append(
                        ParsedRecord(
                            text=md_table,
                            page_number=None,
                            section_title=current_section,
                            source_type=SourceType.TABLE,
                        )
                    )

        flush_buffer()

        if not records:
            raise ParsingError(
                f"DOCX '{file_path}' contained no readable text or tables.",
                user_message="No readable text could be extracted from this DOCX document.",
            )
        return records
