"""Audit event persistence repository."""

from __future__ import annotations

import json
from datetime import datetime, timezone

from core.schemas.document import AuditEvent
from storage.repositories.base import DatabaseManager


class AuditRepository:
    """Stores security and operational audit trail events."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def record(self, event: AuditEvent) -> AuditEvent:
        with self.db.connection() as conn:
            conn.execute(
                """
                INSERT INTO audit_events (
                    event_id, tenant_id, user_id, action, resource_type,
                    resource_id, outcome, details_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.event_id,
                    event.tenant_id,
                    event.user_id,
                    event.action,
                    event.resource_type,
                    event.resource_id,
                    event.outcome,
                    json.dumps(event.details),
                    event.created_at.isoformat(),
                ),
            )
        return event

    def list_events(self, *, tenant_id: str, limit: int = 100) -> list[AuditEvent]:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM audit_events WHERE tenant_id = ? ORDER BY created_at DESC LIMIT ?",
                (tenant_id, limit),
            ).fetchall()
        events: list[AuditEvent] = []
        for row in rows:
            dt = datetime.fromisoformat(row["created_at"])
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            events.append(
                AuditEvent(
                    event_id=row["event_id"],
                    tenant_id=row["tenant_id"],
                    user_id=row["user_id"],
                    action=row["action"],
                    resource_type=row["resource_type"],
                    resource_id=row["resource_id"],
                    outcome=row["outcome"],
                    details=json.loads(row["details_json"]),
                    created_at=dt,
                )
            )
        return events
