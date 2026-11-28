"""Query normalization and follow-up contextualization without altering identifiers."""

from __future__ import annotations

import re
import unicodedata

from core.schemas.answer import ChatMessage, MessageRole

_WHITESPACE_RE = re.compile(r"\s+")
_PRONOUN_HINT_RE = re.compile(
    r"\b(it|its|they|them|their|that|this|those|these|the policy|the document|above|same)\b",
    re.IGNORECASE,
)


def normalize_query(query: str) -> str:
    """Normalize Unicode and whitespace while preserving policy codes, numbers, and acronyms."""
    cleaned = unicodedata.normalize("NFKC", query or "")
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def contextualize_query(
    question: str,
    recent_messages: list[ChatMessage] | None = None,
) -> str:
    """Resolve conversational follow-up references into a standalone retrieval query.

    Retains the original question verbatim and appends concise topic context from the
    most recent user turn when follow-up pronouns/references are detected.
    """
    norm_q = normalize_query(question)
    if not recent_messages or not norm_q:
        return norm_q

    if len(norm_q.split()) >= 12 and not _PRONOUN_HINT_RE.search(norm_q):
        return norm_q

    prior_user_msgs = [
        normalize_query(m.content)
        for m in recent_messages
        if m.role == MessageRole.USER and normalize_query(m.content)
    ]
    if not prior_user_msgs:
        return norm_q

    last_topic = prior_user_msgs[-1]
    if last_topic.lower() == norm_q.lower():
        return norm_q
    if _PRONOUN_HINT_RE.search(norm_q) or len(norm_q.split()) <= 5:
        return f"{norm_q} (context: {last_topic[:200]})"
    return norm_q
