"""Document parsers returning structured page/section records."""

from ingestion.parsers.base import DocumentParser
from ingestion.parsers.docx_parser import DOCXParser
from ingestion.parsers.pdf_parser import PDFParser
from ingestion.parsers.text_parser import TextParser

__all__ = ["DOCXParser", "DocumentParser", "PDFParser", "TextParser"]
