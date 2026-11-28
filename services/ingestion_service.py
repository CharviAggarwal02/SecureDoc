"""Ingestion job orchestration, stage persistence, and retry service."""

from __future__ import annotations

from datetime import datetime, timezone

from config.logging import get_logger
from core.exceptions import AuthorizationError, DocumentNotFoundError
from core.schemas.document import (
    AuditEvent,
    Document,
    DocumentStatus,
    IngestionJob,
    IngestionStage,
    UserContext,
)
from core.security import authorize_document_write
from ingestion.pipeline import IngestionOutcome, IngestionPipeline
from storage.file_storage import FileStorage
from storage.repositories.audit_repo import AuditRepository
from storage.repositories.document_repo import DocumentRepository

logger = get_logger("services.ingestion")


class IngestionService:
    """Manages IngestionJob lifecycle, status updates, and retries."""

    def __init__(
        self,
        *,
        pipeline: IngestionPipeline,
        document_repo: DocumentRepository,
        audit_repo: AuditRepository,
        file_storage: FileStorage,
    ) -> None:
        self.pipeline = pipeline
        self.document_repo = document_repo
        self.audit_repo = audit_repo
        self.file_storage = file_storage
        self.pipeline.stage_callback = self._on_stage_change

    def _on_stage_change(self, job: IngestionJob) -> None:
        self.document_repo.save_job(job)

    def ingest_document(self, document: Document, *, user_context: UserContext) -> IngestionOutcome:
        """Run or re-run ingestion for an already-stored Document."""
        job = IngestionJob(
            document_id=document.document_id,
            tenant_id=document.tenant_id,
            document_version=document.version,
            stage=IngestionStage.QUEUED,
            status="pending",
        )
        self.document_repo.save_job(job)

        document.status = DocumentStatus.PROCESSING
        document.error_message = None
        document.updated_at = datetime.now(timezone.utc)
        self.document_repo.save_document(document)

        local_path = str(self.file_storage.resolve_local_path(document.storage_key))
        try:
            outcome = self.pipeline.run(document, local_path, job)
            document.status = DocumentStatus.INDEXED
            document.chunk_count = len(outcome.chunks)
            document.error_message = None
            document.updated_at = datetime.now(timezone.utc)
            self.document_repo.save_document(document)
            return outcome
        except Exception as exc:
            document.status = DocumentStatus.FAILED
            document.error_message = job.error_message or "Document indexing failed."
            document.updated_at = datetime.now(timezone.utc)
            self.document_repo.save_document(document)
            self.audit_repo.record(
                AuditEvent(
                    tenant_id=user_context.tenant_id,
                    user_id=user_context.user_id,
                    action="document.ingest",
                    resource_type="document",
                    resource_id=document.document_id,
                    outcome="failure",
                    details={"job_id": job.job_id, "error": document.error_message},
                )
            )
            raise

    def retry_failed_job(self, job_id: str, *, user_context: UserContext) -> IngestionOutcome:
        """Retry ingestion for a failed document job."""
        jobs = self.document_repo.list_jobs(tenant_id=user_context.tenant_id, limit=200)
        target = next((j for j in jobs if j.job_id == job_id), None)
        if target is None:
            raise DocumentNotFoundError(f"Ingestion job {job_id} not found.")

        doc = self.document_repo.get_document(
            tenant_id=user_context.tenant_id, document_id=target.document_id
        )
        if doc is None:
            raise DocumentNotFoundError(f"Document {target.document_id} not found.")

        authorize_document_write(user_context, doc)
        outcome = self.ingest_document(doc, user_context=user_context)
        self.audit_repo.record(
            AuditEvent(
                tenant_id=user_context.tenant_id,
                user_id=user_context.user_id,
                action="document.retry_ingestion",
                resource_type="document",
                resource_id=doc.document_id,
                outcome="success",
                details={"previous_job_id": job_id, "new_job_id": outcome.job.job_id},
            )
        )
        return outcome

    def list_jobs(
        self, *, user_context: UserContext, status: str | None = None, limit: int = 100
    ) -> list[IngestionJob]:
        if not user_context.is_admin:
            raise AuthorizationError("Administrator privileges are required to view ingestion jobs.")
        return self.document_repo.list_jobs(
            tenant_id=user_context.tenant_id, status=status, limit=limit
        )
