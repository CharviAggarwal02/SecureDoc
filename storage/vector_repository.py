"""Qdrant vector repository with 768-D validation, hybrid search, and strict filtering."""

from __future__ import annotations

import time
from typing import Any

from qdrant_client import QdrantClient, models

from config.logging import get_logger
from config.settings import Settings
from core.exceptions import EmbeddingDimensionError, VectorStoreError
from core.schemas.chunk import Chunk
from core.schemas.document import Document
from core.schemas.retrieval import RetrievalFilter, RetrievalQuery, RetrievedChunk
from embeddings.base import SparseVectorData
from ingestion.metadata import build_qdrant_payload

logger = get_logger("storage.vector_repository")


class VectorRepository:
    """Encapsulates all Qdrant point mutations and filtered hybrid searches."""

    def __init__(self, client: QdrantClient, settings: Settings) -> None:
        self.client = client
        self.settings = settings
        self.collection_name = settings.qdrant_collection

    def upsert_chunks(
        self,
        *,
        document: Document,
        chunks: list[Chunk],
        dense_vectors: list[list[float]],
        sparse_vectors: list[SparseVectorData],
        batch_size: int = 64,
    ) -> int:
        """Validate 768-D vectors and upsert dense+sparse points with deterministic IDs."""
        if not (len(chunks) == len(dense_vectors) == len(sparse_vectors)):
            raise VectorStoreError("Chunks, dense vectors, and sparse vectors count mismatch.")
        if not chunks:
            return 0

        expected_dim = self.settings.embedding_dimension
        points: list[models.PointStruct] = []
        for chunk, d_vec, s_vec in zip(chunks, dense_vectors, sparse_vectors):
            if len(d_vec) != expected_dim:
                raise EmbeddingDimensionError(
                    f"Refusing upsert: chunk {chunk.chunk_id} vector length {len(d_vec)} != {expected_dim}."
                )
            payload = build_qdrant_payload(chunk, document)
            points.append(
                models.PointStruct(
                    id=chunk.chunk_id,
                    vector={
                        "dense": d_vec,
                        "sparse": models.SparseVector(
                            indices=s_vec.indices,
                            values=s_vec.values,
                        ),
                    },
                    payload=payload,
                )
            )

        try:
            for start in range(0, len(points), batch_size):
                self.client.upsert(
                    collection_name=self.collection_name,
                    points=points[start : start + batch_size],
                    wait=True,
                )
            return len(points)
        except Exception as exc:
            raise VectorStoreError(f"Qdrant upsert failed: {exc}") from exc

    @staticmethod
    def build_filter(
        *,
        tenant_id: str,
        allowed_access_groups: list[str] | None = None,
        filters: RetrievalFilter | None = None,
    ) -> models.Filter:
        """Construct mandatory tenant + server-side ACL filter intersected with caller filters."""
        must: list[models.Condition] = [
            models.FieldCondition(
                key="tenant_id",
                match=models.MatchValue(value=tenant_id),
            )
        ]

        if allowed_access_groups is not None:
            must.append(
                models.FieldCondition(
                    key="access_groups",
                    match=models.MatchAny(any=allowed_access_groups),
                )
            )

        if filters is not None:
            if filters.document_ids:
                must.append(
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchAny(any=filters.document_ids),
                    )
                )
            if filters.file_types:
                must.append(
                    models.FieldCondition(
                        key="file_type",
                        match=models.MatchAny(any=filters.file_types),
                    )
                )
            if filters.categories:
                must.append(
                    models.FieldCondition(
                        key="category",
                        match=models.MatchAny(any=filters.categories),
                    )
                )
            if filters.departments:
                must.append(
                    models.FieldCondition(
                        key="department",
                        match=models.MatchAny(any=filters.departments),
                    )
                )

        return models.Filter(must=must)

    def hybrid_search(
        self,
        *,
        query: RetrievalQuery,
        dense_vector: list[float],
        sparse_vector: SparseVectorData,
        rrf_k: int = 60,
    ) -> tuple[list[RetrievedChunk], dict[str, Any]]:
        """Execute dense and sparse queries with server-side filters and fuse via RRF."""
        if len(dense_vector) != self.settings.embedding_dimension:
            raise EmbeddingDimensionError(
                f"Query dense vector length {len(dense_vector)} != {self.settings.embedding_dimension}."
            )

        allowed_groups: list[str] | None = (
            query.allowed_access_groups if query.allowed_access_groups else None
        )
        qdrant_filter = self.build_filter(
            tenant_id=query.tenant_id,
            allowed_access_groups=allowed_groups,
            filters=query.filters,
        )

        try:
            t_dense = time.perf_counter()
            dense_resp = self.client.query_points(
                collection_name=self.collection_name,
                query=dense_vector,
                using="dense",
                query_filter=qdrant_filter,
                limit=query.dense_top_k,
                with_payload=True,
            )
            dense_ms = (time.perf_counter() - t_dense) * 1000

            t_sparse = time.perf_counter()
            if sparse_vector.indices:
                sparse_resp = self.client.query_points(
                    collection_name=self.collection_name,
                    query=models.SparseVector(
                        indices=sparse_vector.indices,
                        values=sparse_vector.values,
                    ),
                    using="sparse",
                    query_filter=qdrant_filter,
                    limit=query.sparse_top_k,
                    with_payload=True,
                )
                sparse_points = sparse_resp.points
            else:
                sparse_points = []
            sparse_ms = (time.perf_counter() - t_sparse) * 1000

            fused = self._fuse_rrf(
                dense_points=dense_resp.points,
                sparse_points=sparse_points,
                rrf_k=rrf_k,
                limit=query.fused_top_k,
            )

            metrics = {
                "dense_candidate_count": len(dense_resp.points),
                "sparse_candidate_count": len(sparse_points),
                "fused_candidate_count": len(fused),
                "dense_latency_ms": round(dense_ms, 2),
                "sparse_latency_ms": round(sparse_ms, 2),
            }
            return fused, metrics
        except Exception as exc:
            raise VectorStoreError(f"Hybrid search failed: {exc}") from exc

    @staticmethod
    def _fuse_rrf(
        *,
        dense_points: list[Any],
        sparse_points: list[Any],
        rrf_k: int,
        limit: int,
    ) -> list[RetrievedChunk]:
        """Reciprocal Rank Fusion preserving dense, sparse, and fused provenance."""
        merged: dict[str, dict[str, Any]] = {}

        for rank, pt in enumerate(dense_points, start=1):
            payload = pt.payload or {}
            cid = str(payload.get("chunk_id") or pt.id)
            entry = merged.setdefault(cid, {"payload": payload, "rrf": 0.0})
            entry["dense_score"] = float(pt.score)
            entry["rrf"] += 1.0 / (rrf_k + rank)

        for rank, pt in enumerate(sparse_points, start=1):
            payload = pt.payload or {}
            cid = str(payload.get("chunk_id") or pt.id)
            entry = merged.setdefault(cid, {"payload": payload, "rrf": 0.0})
            entry["sparse_score"] = float(pt.score)
            entry["rrf"] += 1.0 / (rrf_k + rank)

        ranked = sorted(merged.values(), key=lambda item: item["rrf"], reverse=True)[:limit]
        results: list[RetrievedChunk] = []
        for item in ranked:
            p = item["payload"]
            rrf_score = round(float(item["rrf"]), 6)
            results.append(
                RetrievedChunk(
                    chunk_id=str(p.get("chunk_id", "")),
                    document_id=str(p.get("document_id", "")),
                    tenant_id=str(p.get("tenant_id", "")),
                    filename=str(p.get("filename", "")),
                    file_type=str(p.get("file_type", "")),
                    page_number=p.get("page_number"),
                    section_title=p.get("section_title"),
                    chunk_index=int(p.get("chunk_index", 0)),
                    document_version=int(p.get("document_version", 1)),
                    text=str(p.get("text", "")),
                    source_type=str(p.get("source_type", "text")),
                    dense_score=item.get("dense_score"),
                    sparse_score=item.get("sparse_score"),
                    rrf_score=rrf_score,
                    final_score=rrf_score,
                    access_groups=list(p.get("access_groups") or []),
                )
            )
        return results

    def count_document_points(
        self, *, tenant_id: str, document_id: str, version: int | None = None
    ) -> int:
        must: list[models.Condition] = [
            models.FieldCondition(key="tenant_id", match=models.MatchValue(value=tenant_id)),
            models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id)),
        ]
        if version is not None:
            must.append(
                models.FieldCondition(
                    key="document_version", match=models.MatchValue(value=version)
                )
            )
        try:
            res = self.client.count(
                collection_name=self.collection_name,
                count_filter=models.Filter(must=must),
                exact=True,
            )
            return int(res.count)
        except Exception as exc:
            raise VectorStoreError(f"Failed counting document points: {exc}") from exc

    def delete_document_points(
        self, *, tenant_id: str, document_id: str, version: int | None = None
    ) -> None:
        must: list[models.Condition] = [
            models.FieldCondition(key="tenant_id", match=models.MatchValue(value=tenant_id)),
            models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id)),
        ]
        if version is not None:
            must.append(
                models.FieldCondition(
                    key="document_version", match=models.MatchValue(value=version)
                )
            )
        try:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.FilterSelector(filter=models.Filter(must=must)),
                wait=True,
            )
        except Exception as exc:
            raise VectorStoreError(f"Failed deleting document points: {exc}") from exc

    def get_document_chunks(
        self, *, tenant_id: str, document_id: str, limit: int = 200
    ) -> list[dict[str, Any]]:
        """Scroll stored chunk payloads for inspection/debugging (tenant-scoped)."""
        try:
            points, _ = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="tenant_id", match=models.MatchValue(value=tenant_id)
                        ),
                        models.FieldCondition(
                            key="document_id", match=models.MatchValue(value=document_id)
                        ),
                    ]
                ),
                limit=limit,
                with_payload=True,
                with_vectors=False,
            )
            payloads = [dict(pt.payload or {}) for pt in points]
            payloads.sort(key=lambda item: int(item.get("chunk_index", 0)))
            return payloads
        except Exception as exc:
            raise VectorStoreError(f"Failed fetching document chunks: {exc}") from exc
