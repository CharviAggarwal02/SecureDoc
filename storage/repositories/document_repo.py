"""Document and ingestion job repository."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone

from core.schemas.document import (
    Document,
    DocumentStatus,
    IngestionJob,
    IngestionStage,
)
from storage.repositories.base import DatabaseManager


def _dt_iso(dt: datetime) -> str:
    return dt.isoformat()


def _parse_dt(value: str) -> datetime:
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


class DocumentRepository:
    """Persists Document records and IngestionJob histories."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    @staticmethod
    def _row_to_document(row: sqlite3.Row) -> Document:
        return Document(
            document_id=row["document_id"],
            tenant_id=row["tenant_id"],
            uploaded_by=row["uploaded_by"],
            filename=row["filename"],
            file_type=row["file_type"],
            storage_key=row["storage_key"],
            checksum=row["checksum"],
            file_size=row["file_size"],
            status=DocumentStatus(row["status"]),
            version=row["version"],
            title=row["title"],
            category=row["category"],
            department=row["department"],
            tags=json.loads(row["tags_json"]),
            access_groups=json.loads(row["access_groups_json"]),
            chunk_count=row["chunk_count"],
            metadata=json.loads(row["metadata_json"]),
            error_message=row["error_message"],
            created_at=_parse_dt(row["created_at"]),
            updated_at=_parse_dt(row["updated_at"]),
        )

    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> IngestionJob:
        return IngestionJob(
            job_id=row["job_id"],
            document_id=row["document_id"],
            tenant_id=row["tenant_id"],
            document_version=row["document_version"],
            stage=IngestionStage(row["stage"]),
            status=row["status"],
            attempt_count=row["attempt_count"],
            chunk_count=row["chunk_count"],
            token_count=row["token_count"],
            duration_ms=row["duration_ms"],
            warnings=json.loads(row["warnings_json"]),
            error_message=row["error_message"],
            created_at=_parse_dt(row["created_at"]),
            updated_at=_parse_dt(row["updated_at"]),
        )

    def save_document(self, doc: Document) -> Document:
        with self.db.connection() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    document_id, tenant_id, uploaded_by, filename, file_type, storage_key,
                    checksum, file_size, status, version, title, category, department,
                    tags_json, access_groups_json, chunk_count, metadata_json, error_message,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(document_id) DO UPDATE SET
                    storage_key=excluded.storage_key,
                    checksum=excluded.checksum,
                    file_size=excluded.file_size,
                    status=excluded.status,
                    version=excluded.version,
                    title=excluded.title,
                    category=excluded.category,
                    department=excluded.department,
                    tags_json=excluded.tags_json,
                    access_groups_json=excluded.access_groups_json,
                    chunk_count=excluded.chunk_count,
                    metadata_json=excluded.metadata_json,
                    error_message=excluded.error_message,
                    updated_at=excluded.updated_at
                """,
                (
                    doc.document_id,
                    doc.tenant_id,
                    doc.uploaded_by,
                    doc.filename,
                    doc.file_type,
                    doc.storage_key,
                    doc.checksum,
                    doc.file_size,
                    doc.status.value,
                    doc.version,
                    doc.title,
                    doc.category,
                    doc.department,
                    json.dumps(doc.tags),
                    json.dumps(doc.access_groups),
                    doc.chunk_count,
                    json.dumps(doc.metadata),
                    doc.error_message,
                    _dt_iso(doc.created_at),
                    _dt_iso(doc.updated_at),
                ),
            )
        return doc

    def get_document(self, *, tenant_id: str, document_id: str) -> Document | None:
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE tenant_id = ? AND document_id = ? AND status != ?",
                (tenant_id, document_id, DocumentStatus.DELETED.value),
            ).fetchone()
        return self._row_to_document(row) if row else None

    def find_by_checksum(self, *, tenant_id: str, checksum: str) -> Document | None:
        with self.db.connection() as conn:
            row = conn.execute(
                """
                SELECT * FROM documents
                WHERE tenant_id = ? AND checksum = ? AND status != ?
                ORDER BY updated_at DESC LIMIT 1
                """,
                (tenant_id, checksum, DocumentStatus.DELETED.value),
            ).fetchone()
        return self._row_to_document(row) if row else None

    def list_documents(
        self,
        *,
        tenant_id: str,
        search: str | None = None,
        file_type: str | None = None,
        category: str | None = None,
        department: str | None = None,
        status: DocumentStatus | None = None,
        include_deleted: bool = False,
        limit: int = 200,
    ) -> list[Document]:
        clauses = ["tenant_id = ?"]
        params: list[object] = [tenant_id]

        if not include_deleted:
            clauses.append("status != ?")
            params.append(DocumentStatus.DELETED.value)
        if status is not None:
            clauses.append("status = ?")
            params.append(status.value)
        if file_type:
            clauses.append("file_type = ?")
            params.append(file_type.lower())
        if category:
            clauses.append("category = ?")
            params.append(category)
        if department:
            clauses.append("department = ?")
            params.append(department)
        if search:
            clauses.append("(LOWER(filename) LIKE ? OR LOWER(COALESCE(title, '')) LIKE ?)")
            pattern = f"%{search.strip().lower()}%"
            params.extend([pattern, pattern])

        sql = f"SELECT * FROM documents WHERE {' AND '.join(clauses)} ORDER BY created_at DESC LIMIT ?"
        params.append(limit)

        with self.db.connection() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
        return [self._row_to_document(r) for r in rows]

    def get_status_counts(self, *, tenant_id: str) -> dict[str, int]:
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT status, COUNT(*) as cnt
                FROM documents
                WHERE tenant_id = ? AND status != ?
                GROUP BY status
                """,
                (tenant_id, DocumentStatus.DELETED.value),
            ).fetchall()
        counts = {row["status"]: int(row["cnt"]) for row in rows}
        total = sum(counts.values())
        return {
            "total": total,
            "indexed": counts.get(DocumentStatus.INDEXED.value, 0),
            "processing": counts.get(DocumentStatus.PROCESSING.value, 0)
            + counts.get(DocumentStatus.UPLOADED.value, 0),
            "failed": counts.get(DocumentStatus.FAILED.value, 0),
        }

    def save_job(self, job: IngestionJob) -> IngestionJob:
        job.updated_at = datetime.now(timezone.utc)
        with self.db.connection() as conn:
            conn.execute(
                """
                INSERT INTO ingestion_jobs (
                    job_id, document_id, tenant_id, document_version, stage, status,
                    attempt_count, chunk_count, token_count, duration_ms, warnings_json,
                    error_message, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    stage=excluded.stage,
                    status=excluded.status,
                    attempt_count=excluded.attempt_count,
                    chunk_count=excluded.chunk_count,
                    token_count=excluded.token_count,
                    duration_ms=excluded.duration_ms,
                    warnings_json=excluded.warnings_json,
                    error_message=excluded.error_message,
                    updated_at=excluded.updated_at
                """,
                (
                    job.job_id,
                    job.document_id,
                    job.tenant_id,
                    job.document_version,
                    job.stage.value,
                    job.status,
                    job.attempt_count,
                    job.chunk_count,
                    job.token_count,
                    job.duration_ms,
                    json.dumps(job.warnings),
                    job.error_message,
                    _dt_iso(job.created_at),
                    _dt_iso(job.updated_at),
                ),
            )
        return job

    def list_jobs(
        self, *, tenant_id: str, status: str | None = None, limit: int = 100
    ) -> list[IngestionJob]:
        clauses = ["tenant_id = ?"]
        params: list[object] = [tenant_id]
        if status:
            clauses.append("status = ?")
            params.append(status)
        sql = (
            f"SELECT * FROM ingestion_jobs WHERE {' AND '.join(clauses)} "
            "ORDER BY created_at DESC LIMIT ?"
        )
        params.append(limit)
        with self.db.connection() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
        return [self._row_to_job(r) for r in rows]

    def get_latest_job_for_document(
        self, *, tenant_id: str, document_id: str
    ) -> IngestionJob | None:
        with self.db.connection() as conn:
            row = conn.execute(
                """
                SELECT * FROM ingestion_jobs
                WHERE tenant_id = ? AND document_id = ?
                ORDER BY created_at DESC LIMIT 1
                """,
                (tenant_id, document_id),
            ).fetchone()
        return self._row_to_job(row) if row else None
