"""Answer generation, citation, conversation, and feedback schemas."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

from core.schemas.retrieval import RetrievedChunk


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Citation(BaseModel):
    """Structured citation pointing to an exact retrieved chunk."""

    chunk_id: str
    document_id: str
    filename: str
    page_number: int | None = None
    section_title: str | None = None
    excerpt: str = ""
    score: float | None = None


class AnswerResponse(BaseModel):
    """Structured grounded answer returned by AnswerService and ChatService."""

    answer: str
    citations: list[Citation] = Field(default_factory=list)
    insufficient_evidence: bool = False
    evidence_status: str = "grounded"  # grounded | partial | insufficient | conflicting
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    model_name: str = ""
    latency_ms: float = 0.0
    token_usage: dict[str, int] = Field(default_factory=dict)


class MessageRole(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"


class ChatMessage(BaseModel):
    """Persisted conversation turn."""

    message_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    conversation_id: str = Field(min_length=1)
    role: MessageRole
    content: str
    citations: list[Citation] = Field(default_factory=list)
    insufficient_evidence: bool = False
    evidence_status: str = "grounded"
    feedback: dict[str, Any] | None = None
    created_at: datetime = Field(default_factory=_utc_now)


class Conversation(BaseModel):
    """Tenant- and user-scoped conversation header."""

    conversation_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    tenant_id: str = Field(min_length=1)
    user_id: str = Field(min_length=1)
    title: str = "New Conversation"
    created_at: datetime = Field(default_factory=_utc_now)
    updated_at: datetime = Field(default_factory=_utc_now)


class FeedbackRating(str, Enum):
    UP = "up"
    DOWN = "down"


class FeedbackRecord(BaseModel):
    """User rating and optional comment on an assistant answer."""

    feedback_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    tenant_id: str = Field(min_length=1)
    user_id: str = Field(min_length=1)
    conversation_id: str = Field(min_length=1)
    message_id: str = Field(min_length=1)
    rating: FeedbackRating
    comment: str = ""
    created_at: datetime = Field(default_factory=_utc_now)
