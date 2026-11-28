"""Document, user context, ingestion job, and audit event schemas."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Role(str, Enum):
    """Enterprise RBAC roles."""

    ORG_ADMIN = "org_admin"
    WORKSPACE_ADMIN = "workspace_admin"
    STANDARD_USER = "standard_user"
    READ_ONLY = "read_only"


class UserContext(BaseModel):
    """Authenticated principal context derived server-side."""

    user_id: str = Field(min_length=1)
    tenant_id: str = Field(min_length=1)
    roles: list[Role] = Field(default_factory=lambda: [Role.STANDARD_USER])
    access_groups: list[str] = Field(default_factory=lambda: ["general"])
    display_name: str = "Enterprise User"

    def has_role(self, *target_roles: Role) -> bool:
        return any(role in self.roles for role in target_roles)

    @property
    def is_admin(self) -> bool:
        return self.has_role(Role.ORG_ADMIN, Role.WORKSPACE_ADMIN)


class DocumentStatus(str, Enum):
    """Lifecycle states of an uploaded document."""

    UPLOADED = "uploaded"
    PROCESSING = "processing"
    INDEXED = "indexed"
    FAILED = "failed"
    DELETING = "deleting"
    DELETED = "deleted"


class Document(BaseModel):
    """Represents one uploaded source file and its metadata."""

    document_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    tenant_id: str = Field(min_length=1)
    uploaded_by: str = Field(min_length=1)
    filename: str = Field(min_length=1)
    file_type: str = Field(min_length=1)
    storage_key: str = Field(min_length=1)
    checksum: str = Field(min_length=32)
    file_size: int = Field(ge=0)
    status: DocumentStatus = DocumentStatus.UPLOADED
    version: int = Field(default=1, ge=1)
    title: str | None = None
    category: str | None = None
    department: str | None = None
    tags: list[str] = Field(default_factory=list)
    access_groups: list[str] = Field(default_factory=lambda: ["general"])
    chunk_count: int = Field(default=0, ge=0)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    metadata: dict[str, Any] = Field(default_factory=dict)
    error_message: str | None = None


class IngestionStage(str, Enum):
    """Observable stages inside the ingestion pipeline."""

    QUEUED = "queued"
    VALIDATING = "validating"
    STORING = "storing"
    EXTRACTING = "extracting"
    CLEANING = "cleaning"
    CHUNKING = "chunking"
    EMBEDDING = "embedding"
    INDEXING = "indexing"
    VERIFYING = "verifying"
    COMPLETED = "completed"
    FAILED = "failed"


class IngestionJob(BaseModel):
    """Tracks deterministic, retryable document ingestion execution."""

    job_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    document_id: str = Field(min_length=1)
    tenant_id: str = Field(min_length=1)
    document_version: int = Field(default=1, ge=1)
    stage: IngestionStage = IngestionStage.QUEUED
    status: str = "pending"
    attempt_count: int = Field(default=0, ge=0)
    chunk_count: int = Field(default=0, ge=0)
    token_count: int = Field(default=0, ge=0)
    duration_ms: float | None = None
    warnings: list[str] = Field(default_factory=list)
    error_message: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class AuditEvent(BaseModel):
    """Security and operational audit trail event."""

    event_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    tenant_id: str = Field(min_length=1)
    user_id: str = Field(min_length=1)
    action: str = Field(min_length=1)
    resource_type: str = Field(min_length=1)
    resource_id: str | None = None
    outcome: Literal["success", "failure", "denied"] = "success"
    details: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)
