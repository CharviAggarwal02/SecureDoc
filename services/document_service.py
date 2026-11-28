"""Document lifecycle application service with RBAC, tenant isolation, and audit logging."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal

from config.logging import correlation_context, get_logger
from config.settings import Settings
from core.exceptions import DocumentNotFoundError, DuplicateDocumentError
from core.schemas.document import AuditEvent, Document, DocumentStatus, UserContext
from core.security import (
    authorize_document_read,
    authorize_document_write,
    authorize_upload,
    validate_user_context,
)
from ingestion.validators import validate_upload
from services.ingestion_service import IngestionService
from storage.file_storage import FileStorage
from storage.repositories.audit_repo import AuditRepository
from storage.repositories.document_repo import DocumentRepository
from storage.vector_repository import VectorRepository

logger = get_logger("services.document")


@dataclass
class UploadResult:
    """Result returned by DocumentService.upload_document."""

    document: Document
    duplicate: bool = False
    chunk_count: int = 0
    warnings: list[str] | None = None


class DocumentService:
    """Handles upload, listing, metadata inspection, re-indexing, and deletion."""

    def __init__(
        self,
        *,
        settings: Settings,
        document_repo: DocumentRepository,
        audit_repo: AuditRepository,
        file_storage: FileStorage,
        vector_repository: VectorRepository,
        ingestion_service: IngestionService,
    ) -> None:
        self.settings = settings
        self.document_repo = document_repo
        self.audit_repo = audit_repo
        self.file_storage = file_storage
        self.vector_repository = vector_repository
        self.ingestion_service = ingestion_service

    def upload_document(
        self,
        *,
        filename: str,
        content: bytes,
        user_context: UserContext,
        title: str | None = None,
        category: str | None = None,
        department: str | None = None,
        tags: list[str] | None = None,
        access_groups: list[str] | None = None,
        duplicate_policy: Literal["return_existing", "new_version", "reject"] = "return_existing",
    ) -> UploadResult:
        authorize_upload(user_context)

        with correlation_context(tenant_id=user_context.tenant_id):
            validated = validate_upload(
                filename,
                content,
                max_size_bytes=self.settings.max_upload_size_bytes,
            )

            existing = self.document_repo.find_by_checksum(
                tenant_id=user_context.tenant_id,
                checksum=validated.checksum,
            )
            if existing is not None:
                if duplicate_policy == "reject":
                    raise DuplicateDocumentError(
                        f"Duplicate document '{existing.filename}' already exists.",
                        existing_document_id=existing.document_id,
                    )
                if duplicate_policy == "return_existing":
                    logger.info(
                        "Duplicate checksum detected for %s; returning existing document %s",
                        validated.safe_filename,
                        existing.document_id,
                    )
                    return UploadResult(
                        document=existing,
                        duplicate=True,
                        chunk_count=existing.chunk_count,
                    )
                # new_version policy: bump existing document version
                doc_id = existing.document_id
                version = existing.version + 1
            else:
                doc_id = str(uuid.uuid4())
                version = 1

            storage_key = self.file_storage.save(
                tenant_id=user_context.tenant_id,
                document_id=doc_id,
                version=version,
                extension=validated.file_type,
                content=content,
            )

            groups = [g.strip() for g in (access_groups or []) if g and g.strip()] or ["general"]
            clean_tags = [t.strip() for t in (tags or []) if t and t.strip()]

            doc = Document(
                document_id=doc_id,
                tenant_id=user_context.tenant_id,
                uploaded_by=user_context.user_id,
                filename=validated.safe_filename,
                file_type=validated.file_type,
                storage_key=storage_key,
                checksum=validated.checksum,
                file_size=validated.file_size,
                status=DocumentStatus.UPLOADED,
                version=version,
                title=(title or "").strip() or validated.safe_filename,
                category=(category or "").strip() or None,
                department=(department or "").strip() or None,
                tags=clean_tags,
                access_groups=groups,
                metadata={"detected_mime": validated.detected_mime},
            )
            self.document_repo.save_document(doc)

            outcome = self.ingestion_service.ingest_document(doc, user_context=user_context)
            self.audit_repo.record(
                AuditEvent(
                    tenant_id=user_context.tenant_id,
                    user_id=user_context.user_id,
                    action="document.upload",
                    resource_type="document",
                    resource_id=doc.document_id,
                    outcome="success",
                    details={
                        "filename": doc.filename,
                        "file_type": doc.file_type,
                        "version": doc.version,
                        "chunk_count": len(outcome.chunks),
                    },
                )
            )
            return UploadResult(
                document=outcome.document,
                duplicate=False,
                chunk_count=len(outcome.chunks),
                warnings=outcome.warnings,
            )

    def get_document(self, document_id: str, *, user_context: UserContext) -> Document:
        validate_user_context(user_context)
        doc = self.document_repo.get_document(
            tenant_id=user_context.tenant_id,
            document_id=document_id,
        )
        if doc is None:
            raise DocumentNotFoundError(f"Document {document_id} not found.")
        authorize_document_read(user_context, doc)
        return doc

    def list_documents(
        self,
        *,
        user_context: UserContext,
        search: str | None = None,
        file_type: str | None = None,
        category: str | None = None,
        department: str | None = None,
        status: DocumentStatus | None = None,
    ) -> list[Document]:
        validate_user_context(user_context)
        docs = self.document_repo.list_documents(
            tenant_id=user_context.tenant_id,
            search=search,
            file_type=file_type,
            category=category,
            department=department,
            status=status,
        )
        authorized: list[Document] = []
        for doc in docs:
            try:
                authorize_document_read(user_context, doc)
                authorized.append(doc)
            except Exception:
                continue
        return authorized

    def reindex_document(self, document_id: str, *, user_context: UserContext) -> Document:
        validate_user_context(user_context)
        doc = self.document_repo.get_document(
            tenant_id=user_context.tenant_id,
            document_id=document_id,
        )
        if doc is None:
            raise DocumentNotFoundError(f"Document {document_id} not found.")
        authorize_document_write(user_context, doc)

        self.vector_repository.delete_document_points(
            tenant_id=doc.tenant_id,
            document_id=doc.document_id,
        )
        outcome = self.ingestion_service.ingest_document(doc, user_context=user_context)
        self.audit_repo.record(
            AuditEvent(
                tenant_id=user_context.tenant_id,
                user_id=user_context.user_id,
                action="document.reindex",
                resource_type="document",
                resource_id=doc.document_id,
                outcome="success",
                details={"version": doc.version, "chunk_count": len(outcome.chunks)},
            )
        )
        return outcome.document

    def delete_document(self, document_id: str, *, user_context: UserContext) -> None:
        validate_user_context(user_context)
        doc = self.document_repo.get_document(
            tenant_id=user_context.tenant_id,
            document_id=document_id,
        )
        if doc is None:
            raise DocumentNotFoundError(f"Document {document_id} not found.")
        authorize_document_write(user_context, doc)

        doc.status = DocumentStatus.DELETING
        doc.updated_at = datetime.now(timezone.utc)
        self.document_repo.save_document(doc)

        self.vector_repository.delete_document_points(
            tenant_id=doc.tenant_id,
            document_id=doc.document_id,
        )
        self.file_storage.delete(doc.storage_key)

        doc.status = DocumentStatus.DELETED
        doc.chunk_count = 0
        doc.updated_at = datetime.now(timezone.utc)
        self.document_repo.save_document(doc)

        self.audit_repo.record(
            AuditEvent(
                tenant_id=user_context.tenant_id,
                user_id=user_context.user_id,
                action="document.delete",
                resource_type="document",
                resource_id=doc.document_id,
                outcome="success",
                details={"filename": doc.filename},
            )
        )

    def get_document_chunks(self, document_id: str, *, user_context: UserContext) -> list[dict]:
        doc = self.get_document(document_id, user_context=user_context)
        return self.vector_repository.get_document_chunks(
            tenant_id=doc.tenant_id,
            document_id=doc.document_id,
        )

    def get_dashboard_metrics(self, *, user_context: UserContext) -> dict[str, int]:
        validate_user_context(user_context)
        return self.document_repo.get_status_counts(tenant_id=user_context.tenant_id)
