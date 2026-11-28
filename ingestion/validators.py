"""Upload validation: extension, magic-byte MIME detection, size, corruption, and safety checks."""

from __future__ import annotations

import hashlib
import io
import zipfile
from dataclasses import dataclass
from pathlib import Path

from core.exceptions import ValidationError

ALLOWED_EXTENSIONS: dict[str, str] = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".txt": "txt",
    ".md": "md",
    ".markdown": "md",
}


@dataclass(frozen=True)
class ValidatedFile:
    """Result of validating an uploaded file's bytes and metadata."""

    safe_filename: str
    file_type: str
    detected_mime: str
    file_size: int
    checksum: str


def compute_sha256(content: bytes) -> str:
    """Compute SHA-256 hex digest for duplicate detection and integrity."""
    return hashlib.sha256(content).hexdigest()


def sanitize_display_filename(filename: str) -> str:
    """Return a clean basename without directory traversal segments."""
    base = Path(filename or "untitled").name.strip()
    if not base or base in {".", ".."}:
        raise ValidationError("Filename is empty or invalid.")
    # Remove control characters
    cleaned = "".join(ch for ch in base if ord(ch) >= 32 and ch not in {"/", "\\", "\x00"})
    if not cleaned:
        raise ValidationError("Filename contains only invalid characters.")
    return cleaned


def detect_file_type_from_bytes(content: bytes, claimed_extension: str) -> tuple[str, str]:
    """Verify file magic bytes / structure rather than trusting filename extension alone."""
    ext = claimed_extension.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValidationError(
            f"Unsupported file extension '{claimed_extension}'. "
            f"Allowed formats: {', '.join(sorted(ALLOWED_EXTENSIONS))}."
        )

    expected_type = ALLOWED_EXTENSIONS[ext]

    if expected_type == "pdf":
        # PDF signature may appear within the first 1024 bytes per PDF spec, usually at offset 0
        if b"%PDF-" not in content[:1024]:
            raise ValidationError(
                "File has a .pdf extension but does not contain a valid PDF header."
            )
        _check_pdf_readability(content)
        return "pdf", "application/pdf"

    if expected_type == "docx":
        if not content.startswith(b"PK\x03\x04"):
            raise ValidationError(
                "File has a .docx extension but is not a valid ZIP/DOCX container."
            )
        try:
            with zipfile.ZipFile(io.BytesIO(content)) as zf:
                names = set(zf.namelist())
                if "word/document.xml" not in names:
                    raise ValidationError(
                        "File is a ZIP archive but not a valid DOCX document (missing word/document.xml)."
                    )
        except zipfile.BadZipFile as exc:
            raise ValidationError("Corrupt DOCX archive could not be opened.") from exc
        return (
            "docx",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )

    # TXT or MD
    if b"\x00" in content[:4096]:
        raise ValidationError("Text/Markdown upload appears to be a binary file.")
    try:
        content.decode("utf-8")
    except UnicodeDecodeError:
        try:
            content.decode("utf-8-sig")
        except UnicodeDecodeError:
            try:
                content.decode("cp1252")
            except UnicodeDecodeError as exc:
                raise ValidationError(
                    "Text/Markdown file encoding is unsupported or file is binary."
                ) from exc

    mime = "text/markdown" if expected_type == "md" else "text/plain"
    return expected_type, mime


def _check_pdf_readability(content: bytes) -> None:
    """Detect encrypted/password-protected or structurally corrupt PDFs early."""
    try:
        import pymupdf

        with pymupdf.open(stream=content, filetype="pdf") as doc:
            if doc.needs_pass:
                raise ValidationError(
                    "Password-protected PDFs are not supported. Please upload an unlocked PDF."
                )
            if doc.page_count == 0:
                raise ValidationError("PDF contains zero pages.")
    except ValidationError:
        raise
    except Exception as exc:
        raise ValidationError(f"PDF file appears corrupt or unreadable: {exc}") from exc


def validate_upload(
    filename: str,
    content: bytes,
    *,
    max_size_bytes: int,
) -> ValidatedFile:
    """Validate uploaded filename, size, non-emptiness, magic bytes/MIME, and compute SHA-256."""
    safe_name = sanitize_display_filename(filename)
    if not content:
        raise ValidationError("Uploaded file is empty.")

    file_size = len(content)
    if file_size > max_size_bytes:
        max_mb = max_size_bytes / (1024 * 1024)
        raise ValidationError(
            f"File size ({file_size / (1024 * 1024):.2f} MB) exceeds maximum limit of {max_mb:.0f} MB."
        )

    ext = Path(safe_name).suffix.lower()
    file_type, mime = detect_file_type_from_bytes(content, ext)
    checksum = compute_sha256(content)

    return ValidatedFile(
        safe_filename=safe_name,
        file_type=file_type,
        detected_mime=mime,
        file_size=file_size,
        checksum=checksum,
    )
