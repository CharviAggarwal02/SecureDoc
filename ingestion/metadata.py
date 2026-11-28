"""Deterministic point IDs, content hashes, and Qdrant payload builder."""

from __future__ import annotations

import hashlib
import uuid
from typing import Any

from core.schemas.chunk import Chunk
from core.schemas.document import Document

_POINT_NAMESPACE = uuid.UUID("7f3d5d38-9a21-4c9b-b92a-22a99c62f4b1")


def compute_deterministic_point_id(document_id: str, version: int, chunk_index: int) -> str:
    """Generate a deterministic UUIDv5 from document_id + version + chunk_index."""
    seed = f"{document_id}:v{version}:chunk:{chunk_index}"
    return str(uuid.uuid5(_POINT_NAMESPACE, seed))


def compute_content_hash(text: str) -> str:
    """SHA-256 hash of normalized chunk text."""
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def build_qdrant_payload(chunk: Chunk, document: Document) -> dict[str, Any]:
    """Construct searchable Qdrant payload matching specification Section 6.3."""
    return {
        "chunk_id": chunk.chunk_id,
        "document_id": chunk.document_id,
        "tenant_id": chunk.tenant_id,
        "uploaded_by": document.uploaded_by,
        "filename": document.filename,
        "file_type": document.file_type,
        "page_number": chunk.page_number,
        "section_title": chunk.section_title,
        "chunk_index": chunk.chunk_index,
        "document_version": document.version,
        "access_groups": list(document.access_groups),
        "category": document.category,
        "department": document.department,
        "source_type": chunk.source_type.value,
        "token_count": chunk.token_count,
        "created_at": document.created_at.isoformat(),
        "content_hash": chunk.content_hash,
        "text": chunk.text,
    }
