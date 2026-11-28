"""Feedback and admin diagnostics service."""

from __future__ import annotations

from typing import Any

from config.settings import Settings
from core.exceptions import DocumentNotFoundError
from core.schemas.answer import FeedbackRating, FeedbackRecord
from core.schemas.document import AuditEvent, UserContext
from core.security import authorize_admin_action, validate_user_context
from qdrant_client import QdrantClient
from storage.qdrant_client import check_qdrant_health, ensure_collection
from storage.repositories.audit_repo import AuditRepository
from storage.repositories.conversation_repo import ConversationRepository
from storage.repositories.document_repo import DocumentRepository
from storage.repositories.feedback_repo import FeedbackRepository


class FeedbackService:
    """Collects user feedback and exposes authorized system diagnostics."""

    def __init__(
        self,
        *,
        settings: Settings,
        qdrant_client: QdrantClient,
        feedback_repo: FeedbackRepository,
        conversation_repo: ConversationRepository,
        document_repo: DocumentRepository,
        audit_repo: AuditRepository,
    ) -> None:
        self.settings = settings
        self.qdrant_client = qdrant_client
        self.feedback_repo = feedback_repo
        self.conversation_repo = conversation_repo
        self.document_repo = document_repo
        self.audit_repo = audit_repo

    def submit_feedback(
        self,
        *,
        conversation_id: str,
        message_id: str,
        rating: FeedbackRating,
        comment: str = "",
        user_context: UserContext,
    ) -> FeedbackRecord:
        validate_user_context(user_context)
        conv = self.conversation_repo.get_conversation(
            tenant_id=user_context.tenant_id,
            user_id=user_context.user_id,
            conversation_id=conversation_id,
        )
        if conv is None:
            raise DocumentNotFoundError(
                f"Conversation {conversation_id} not found.",
                user_message="Conversation was not found.",
            )

        record = FeedbackRecord(
            tenant_id=user_context.tenant_id,
            user_id=user_context.user_id,
            conversation_id=conversation_id,
            message_id=message_id,
            rating=rating,
            comment=comment.strip(),
        )
        self.feedback_repo.save_feedback(record)
        self.conversation_repo.update_message_feedback(
            message_id=message_id,
            feedback={"rating": rating.value, "comment": record.comment},
        )
        self.audit_repo.record(
            AuditEvent(
                tenant_id=user_context.tenant_id,
                user_id=user_context.user_id,
                action="feedback.submit",
                resource_type="chat_message",
                resource_id=message_id,
                outcome="success",
                details={"rating": rating.value},
            )
        )
        return record

    def list_feedback(self, *, user_context: UserContext, limit: int = 100) -> list[FeedbackRecord]:
        authorize_admin_action(user_context)
        return self.feedback_repo.list_feedback(tenant_id=user_context.tenant_id, limit=limit)

    def get_diagnostics(self, *, user_context: UserContext) -> dict[str, Any]:
        authorize_admin_action(user_context)
        qdrant_health = check_qdrant_health(self.qdrant_client, self.settings)
        jobs = self.document_repo.list_jobs(tenant_id=user_context.tenant_id, limit=50)
        failed_jobs = [j for j in jobs if j.status == "failed"]
        audit_events = self.audit_repo.list_events(tenant_id=user_context.tenant_id, limit=50)
        feedback_items = self.feedback_repo.list_feedback(tenant_id=user_context.tenant_id, limit=100)

        return {
            "qdrant": qdrant_health,
            "embedding": {
                "provider": self.settings.embedding_provider,
                "model": self.settings.embedding_model,
                "dimension": self.settings.embedding_dimension,
                "version": self.settings.embedding_model_version,
                "sparse_encoder": self.settings.sparse_encoder,
            },
            "llm": {
                "provider": self.settings.llm_provider,
                "model": self.settings.llm_model,
            },
            "jobs": jobs,
            "failed_jobs": failed_jobs,
            "audit_events": audit_events,
            "feedback_summary": {
                "total": len(feedback_items),
                "up": sum(1 for f in feedback_items if f.rating == FeedbackRating.UP),
                "down": sum(1 for f in feedback_items if f.rating == FeedbackRating.DOWN),
            },
        }

    def initialize_qdrant_collection(self, *, user_context: UserContext) -> dict[str, Any]:
        authorize_admin_action(user_context)
        result = ensure_collection(self.qdrant_client, self.settings)
        self.audit_repo.record(
            AuditEvent(
                tenant_id=user_context.tenant_id,
                user_id=user_context.user_id,
                action="admin.qdrant_setup",
                resource_type="qdrant_collection",
                resource_id=self.settings.qdrant_collection,
                outcome="success",
                details=result,
            )
        )
        return result
