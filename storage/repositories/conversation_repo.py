"""Conversation and message persistence repository."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone

from core.schemas.answer import ChatMessage, Citation, Conversation, MessageRole
from storage.repositories.base import DatabaseManager


def _parse_dt(value: str) -> datetime:
    dt = datetime.fromisoformat(value)
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt


class ConversationRepository:
    """Persists tenant- and user-scoped conversations and messages."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    @staticmethod
    def _row_to_conversation(row: sqlite3.Row) -> Conversation:
        return Conversation(
            conversation_id=row["conversation_id"],
            tenant_id=row["tenant_id"],
            user_id=row["user_id"],
            title=row["title"],
            created_at=_parse_dt(row["created_at"]),
            updated_at=_parse_dt(row["updated_at"]),
        )

    @staticmethod
    def _row_to_message(row: sqlite3.Row) -> ChatMessage:
        raw_cits = json.loads(row["citations_json"])
        citations = [Citation.model_validate(c) for c in raw_cits]
        fb = json.loads(row["feedback_json"]) if row["feedback_json"] else None
        return ChatMessage(
            message_id=row["message_id"],
            conversation_id=row["conversation_id"],
            role=MessageRole(row["role"]),
            content=row["content"],
            citations=citations,
            insufficient_evidence=bool(row["insufficient_evidence"]),
            evidence_status=row["evidence_status"],
            feedback=fb,
            created_at=_parse_dt(row["created_at"]),
        )

    def save_conversation(self, conv: Conversation) -> Conversation:
        conv.updated_at = datetime.now(timezone.utc)
        with self.db.connection() as conn:
            conn.execute(
                """
                INSERT INTO conversations (conversation_id, tenant_id, user_id, title, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(conversation_id) DO UPDATE SET
                    title=excluded.title,
                    updated_at=excluded.updated_at
                """,
                (
                    conv.conversation_id,
                    conv.tenant_id,
                    conv.user_id,
                    conv.title,
                    conv.created_at.isoformat(),
                    conv.updated_at.isoformat(),
                ),
            )
        return conv

    def get_conversation(
        self, *, tenant_id: str, user_id: str, conversation_id: str
    ) -> Conversation | None:
        with self.db.connection() as conn:
            row = conn.execute(
                """
                SELECT * FROM conversations
                WHERE conversation_id = ? AND tenant_id = ? AND user_id = ?
                """,
                (conversation_id, tenant_id, user_id),
            ).fetchone()
        return self._row_to_conversation(row) if row else None

    def list_conversations(
        self, *, tenant_id: str, user_id: str | None = None, limit: int = 50
    ) -> list[Conversation]:
        clauses = ["tenant_id = ?"]
        params: list[object] = [tenant_id]
        if user_id:
            clauses.append("user_id = ?")
            params.append(user_id)
        params.append(limit)
        sql = (
            f"SELECT * FROM conversations WHERE {' AND '.join(clauses)} "
            "ORDER BY updated_at DESC LIMIT ?"
        )
        with self.db.connection() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
        return [self._row_to_conversation(r) for r in rows]

    def rename_conversation(
        self, *, tenant_id: str, user_id: str, conversation_id: str, title: str
    ) -> bool:
        now = datetime.now(timezone.utc).isoformat()
        with self.db.connection() as conn:
            cur = conn.execute(
                """
                UPDATE conversations SET title = ?, updated_at = ?
                WHERE conversation_id = ? AND tenant_id = ? AND user_id = ?
                """,
                (title.strip(), now, conversation_id, tenant_id, user_id),
            )
        return cur.rowcount > 0

    def add_message(self, msg: ChatMessage) -> ChatMessage:
        with self.db.connection() as conn:
            conn.execute(
                """
                INSERT INTO chat_messages (
                    message_id, conversation_id, role, content, citations_json,
                    insufficient_evidence, evidence_status, feedback_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    msg.message_id,
                    msg.conversation_id,
                    msg.role.value,
                    msg.content,
                    json.dumps([c.model_dump() for c in msg.citations]),
                    1 if msg.insufficient_evidence else 0,
                    msg.evidence_status,
                    json.dumps(msg.feedback) if msg.feedback is not None else None,
                    msg.created_at.isoformat(),
                ),
            )
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE conversation_id = ?",
                (msg.created_at.isoformat(), msg.conversation_id),
            )
        return msg

    def get_messages(
        self, *, conversation_id: str, limit: int | None = None
    ) -> list[ChatMessage]:
        with self.db.connection() as conn:
            if limit is not None:
                rows = conn.execute(
                    """
                    SELECT * FROM (
                        SELECT * FROM chat_messages
                        WHERE conversation_id = ?
                        ORDER BY created_at DESC LIMIT ?
                    ) sub ORDER BY created_at ASC
                    """,
                    (conversation_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM chat_messages WHERE conversation_id = ? ORDER BY created_at ASC",
                    (conversation_id,),
                ).fetchall()
        return [self._row_to_message(r) for r in rows]

    def update_message_feedback(self, *, message_id: str, feedback: dict) -> None:
        with self.db.connection() as conn:
            conn.execute(
                "UPDATE chat_messages SET feedback_json = ? WHERE message_id = ?",
                (json.dumps(feedback), message_id),
            )
