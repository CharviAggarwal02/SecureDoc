"""Hybrid retrieval orchestrator combining dense, sparse, RRF fusion, ACLs, and optional reranking."""

from __future__ import annotations

import time

from config.logging import correlation_context, get_logger
from config.settings import Settings
from core.exceptions import ValidationError
from core.schemas.document import UserContext
from core.schemas.retrieval import (
    RetrievalFilter,
    RetrievalQuery,
    RetrievalResult,
    RetrievedChunk,
)
from core.security import effective_access_groups, validate_user_context
from embeddings.base import DenseEmbedder, SparseEncoder
from retrieval.query_preprocessor import normalize_query
from retrieval.reranker import CrossEncoderReranker, NoOpReranker, Reranker
from storage.vector_repository import VectorRepository

logger = get_logger("retrieval.hybrid_search")


class HybridRetriever:
    """Executes tenant-isolated hybrid retrieval over Qdrant."""

    def __init__(
        self,
        *,
        settings: Settings,
        dense_embedder: DenseEmbedder,
        sparse_encoder: SparseEncoder,
        vector_repository: VectorRepository,
        reranker: Reranker | None = None,
    ) -> None:
        self.settings = settings
        self.dense_embedder = dense_embedder
        self.sparse_encoder = sparse_encoder
        self.vector_repository = vector_repository
        if reranker is not None:
            self.reranker = reranker
        elif settings.reranker_enabled:
            self.reranker = CrossEncoderReranker(settings.reranker_model)
        else:
            self.reranker = NoOpReranker()

    def search(
        self,
        *,
        query: str,
        user_context: UserContext,
        filters: RetrievalFilter | None = None,
        top_k: int | None = None,
    ) -> RetrievalResult:
        """Perform dense + sparse retrieval with mandatory server-side tenant/ACL filtering."""
        validate_user_context(user_context)
        normalized = normalize_query(query)
        if not normalized:
            raise ValidationError("Search query cannot be empty.")

        active_filters = filters or RetrievalFilter()
        allowed_groups = effective_access_groups(user_context, active_filters.access_groups)
        final_k = top_k or self.settings.final_context_k

        retrieval_query = RetrievalQuery(
            raw_query=query,
            normalized_query=normalized,
            tenant_id=user_context.tenant_id,
            allowed_access_groups=allowed_groups or [],
            filters=active_filters,
            dense_top_k=self.settings.dense_top_k,
            sparse_top_k=self.settings.sparse_top_k,
            fused_top_k=self.settings.fused_top_k,
            final_top_k=final_k,
        )

        with correlation_context(tenant_id=user_context.tenant_id):
            t_start = time.perf_counter()
            dense_vec = self.dense_embedder.embed_query(normalized)
            sparse_vec = self.sparse_encoder.encode_query(normalized)

            fused_chunks, metrics = self.vector_repository.hybrid_search(
                query=retrieval_query,
                dense_vector=dense_vec,
                sparse_vector=sparse_vec,
                rrf_k=self.settings.rrf_k,
            )

            deduped = self._deduplicate_chunks(fused_chunks)

            t_rerank = time.perf_counter()
            reranked = self.reranker.rerank(normalized, deduped, final_k)
            rerank_ms = (time.perf_counter() - t_rerank) * 1000
            total_ms = (time.perf_counter() - t_start) * 1000

            logger.info(
                "Hybrid search completed: dense=%d sparse=%d fused=%d final=%d total_ms=%.1f",
                metrics["dense_candidate_count"],
                metrics["sparse_candidate_count"],
                metrics["fused_candidate_count"],
                len(reranked),
                total_ms,
            )

            return RetrievalResult(
                query=query,
                normalized_query=normalized,
                chunks=reranked,
                dense_candidate_count=metrics["dense_candidate_count"],
                sparse_candidate_count=metrics["sparse_candidate_count"],
                fused_candidate_count=metrics["fused_candidate_count"],
                dense_latency_ms=metrics["dense_latency_ms"],
                sparse_latency_ms=metrics["sparse_latency_ms"],
                rerank_latency_ms=round(rerank_ms, 2),
                total_latency_ms=round(total_ms, 2),
            )

    @staticmethod
    def _deduplicate_chunks(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Keep highest-ranked copy if duplicate chunk IDs or identical text per doc occur."""
        seen_ids: set[str] = set()
        seen_doc_text: set[tuple[str, str]] = set()
        unique: list[RetrievedChunk] = []
        for chunk in chunks:
            key = (chunk.document_id, chunk.text.strip())
            if chunk.chunk_id in seen_ids or key in seen_doc_text:
                continue
            seen_ids.add(chunk.chunk_id)
            seen_doc_text.add(key)
            unique.append(chunk)
        return unique
