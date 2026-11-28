"""Retrieval request, filter, and result schemas."""

from __future__ import annotations

from pydantic import BaseModel, Field


class RetrievalFilter(BaseModel):
    """Caller-supplied narrowing filters (always intersected with server-side ACL)."""

    document_ids: list[str] | None = None
    file_types: list[str] | None = None
    categories: list[str] | None = None
    departments: list[str] | None = None
    access_groups: list[str] | None = None


class RetrievalQuery(BaseModel):
    """Normalized retrieval query request."""

    raw_query: str = Field(min_length=1)
    normalized_query: str = Field(min_length=1)
    tenant_id: str = Field(min_length=1)
    allowed_access_groups: list[str] = Field(default_factory=list)
    filters: RetrievalFilter = Field(default_factory=RetrievalFilter)
    dense_top_k: int = Field(default=20, ge=1, le=100)
    sparse_top_k: int = Field(default=20, ge=1, le=100)
    fused_top_k: int = Field(default=20, ge=1, le=100)
    final_top_k: int = Field(default=6, ge=1, le=30)


class RetrievedChunk(BaseModel):
    """A retrieved chunk with fusion/rerank scores and provenance."""

    chunk_id: str
    document_id: str
    tenant_id: str
    filename: str
    file_type: str = ""
    page_number: int | None = None
    section_title: str | None = None
    chunk_index: int = 0
    document_version: int = 1
    text: str
    source_type: str = "text"
    dense_score: float | None = None
    sparse_score: float | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None
    final_score: float = 0.0
    access_groups: list[str] = Field(default_factory=list)


class RetrievalResult(BaseModel):
    """Full hybrid retrieval output including observability metrics."""

    query: str
    normalized_query: str
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    dense_candidate_count: int = 0
    sparse_candidate_count: int = 0
    fused_candidate_count: int = 0
    dense_latency_ms: float = 0.0
    sparse_latency_ms: float = 0.0
    rerank_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
