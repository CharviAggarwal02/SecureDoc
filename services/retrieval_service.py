"""Retrieval application service enforcing authorization and audit metadata."""

from __future__ import annotations

from core.schemas.document import AuditEvent, UserContext
from core.schemas.retrieval import RetrievalFilter, RetrievalResult
from core.security import validate_user_context
from retrieval.hybrid_search import HybridRetriever
from storage.repositories.audit_repo import AuditRepository


class RetrievalService:
    """Authorized hybrid search service used by UI, chat, and future agents."""

    def __init__(
        self,
        *,
        retriever: HybridRetriever,
        audit_repo: AuditRepository,
    ) -> None:
        self.retriever = retriever
        self.audit_repo = audit_repo

    def search(
        self,
        *,
        query: str,
        user_context: UserContext,
        filters: RetrievalFilter | None = None,
        top_k: int | None = None,
    ) -> RetrievalResult:
        validate_user_context(user_context)
        result = self.retriever.search(
            query=query,
            user_context=user_context,
            filters=filters,
            top_k=top_k,
        )
        self.audit_repo.record(
            AuditEvent(
                tenant_id=user_context.tenant_id,
                user_id=user_context.user_id,
                action="retrieval.search",
                resource_type="vector_index",
                outcome="success",
                details={
                    "result_count": len(result.chunks),
                    "dense_candidates": result.dense_candidate_count,
                    "sparse_candidates": result.sparse_candidate_count,
                    "total_latency_ms": result.total_latency_ms,
                },
            )
        )
        return result
