"""Feedback persistence repository."""

from __future__ import annotations

from datetime import datetime, timezone

from core.schemas.answer import FeedbackRating, FeedbackRecord
from storage.repositories.base import DatabaseManager


class FeedbackRepository:
    """Stores and summarizes user answer feedback."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def save_feedback(self, record: FeedbackRecord) -> FeedbackRecord:
        with self.db.connection() as conn:
            conn.execute(
                """
                INSERT INTO feedback (
                    feedback_id, tenant_id, user_id, conversation_id, message_id,
                    rating, comment, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.feedback_id,
                    record.tenant_id,
                    record.user_id,
                    record.conversation_id,
                    record.message_id,
                    record.rating.value,
                    record.comment,
                    record.created_at.isoformat(),
                ),
            )
        return record

    def list_feedback(self, *, tenant_id: str, limit: int = 100) -> list[FeedbackRecord]:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM feedback WHERE tenant_id = ? ORDER BY created_at DESC LIMIT ?",
                (tenant_id, limit),
            ).fetchall()
        records: list[FeedbackRecord] = []
        for row in rows:
            dt = datetime.fromisoformat(row["created_at"])
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            records.append(
                FeedbackRecord(
                    feedback_id=row["feedback_id"],
                    tenant_id=row["tenant_id"],
                    user_id=row["user_id"],
                    conversation_id=row["conversation_id"],
                    message_id=row["message_id"],
                    rating=FeedbackRating(row["rating"]),
                    comment=row["comment"],
                    created_at=dt,
                )
            )
        return records
