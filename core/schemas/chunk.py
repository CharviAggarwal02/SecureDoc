"""Parsed record and chunk data contracts."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class SourceType(str, Enum):
    """Origin type of an extracted segment or chunk."""

    TEXT = "text"
    OCR = "ocr"
    TABLE = "table"


class ParsedRecord(BaseModel):
    """Structured output unit produced by a DocumentParser."""

    text: str
    page_number: int | None = Field(default=None, ge=1)
    section_title: str | None = None
    source_type: SourceType = SourceType.TEXT
    ocr_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    warnings: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class Chunk(BaseModel):
    """Unit of retrieval, indexing, and citation."""

    chunk_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    document_id: str = Field(min_length=1)
    tenant_id: str = Field(min_length=1)
    uploaded_by: str = Field(default="system")
    filename: str = Field(default="")
    file_type: str = Field(default="")
    document_version: int = Field(default=1, ge=1)
    access_groups: list[str] = Field(default_factory=lambda: ["general"])
    chunk_index: int = Field(ge=0)
    text: str = Field(min_length=1)
    page_number: int | None = Field(default=None, ge=1)
    section_title: str | None = None
    char_start: int | None = Field(default=None, ge=0)
    char_end: int | None = Field(default=None, ge=0)
    token_count: int = Field(ge=0)
    content_hash: str = Field(min_length=32)
    source_type: SourceType = SourceType.TEXT
    category: str | None = None
    department: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
