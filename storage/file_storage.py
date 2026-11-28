"""File storage abstraction so local disk can later be swapped for object storage."""

from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from pathlib import Path

from core.exceptions import StorageError


class FileStorage(ABC):
    """Abstract storage contract for uploaded documents."""

    @abstractmethod
    def save(
        self, *, tenant_id: str, document_id: str, version: int, extension: str, content: bytes
    ) -> str:
        """Persist raw bytes and return an opaque storage_key."""

    @abstractmethod
    def read(self, storage_key: str) -> bytes:
        """Read bytes for a given storage_key."""

    @abstractmethod
    def resolve_local_path(self, storage_key: str) -> Path:
        """Return a safe local filesystem path for parsers."""

    @abstractmethod
    def delete(self, storage_key: str) -> None:
        """Delete stored bytes if present."""

    @abstractmethod
    def exists(self, storage_key: str) -> bool:
        """Check whether storage_key exists."""


class LocalFileStorage(FileStorage):
    """Local filesystem implementation using internal UUID storage keys (no user filenames)."""

    def __init__(self, base_dir: Path | str) -> None:
        self.base_dir = Path(base_dir).resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _safe_segment(value: str) -> str:
        cleaned = "".join(ch for ch in value if ch.isalnum() or ch in {"-", "_"})
        if not cleaned:
            raise StorageError("Invalid storage path segment.")
        return cleaned

    def _resolve_key(self, storage_key: str) -> Path:
        if not storage_key or storage_key.startswith("/") or "\\" in storage_key:
            raise StorageError("Invalid storage key format.")
        candidate = (self.base_dir / storage_key).resolve()
        if self.base_dir not in candidate.parents and candidate != self.base_dir:
            raise StorageError("Storage key escapes configured base directory.")
        return candidate

    def save(
        self, *, tenant_id: str, document_id: str, version: int, extension: str, content: bytes
    ) -> str:
        safe_tenant = self._safe_segment(tenant_id)
        safe_doc = self._safe_segment(document_id)
        safe_ext = "".join(ch for ch in extension.lower() if ch.isalnum())
        object_name = f"v{version}_{uuid.uuid4().hex}"
        if safe_ext:
            object_name = f"{object_name}.{safe_ext}"
        storage_key = f"{safe_tenant}/{safe_doc}/{object_name}"

        target = self._resolve_key(storage_key)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        return storage_key

    def read(self, storage_key: str) -> bytes:
        path = self._resolve_key(storage_key)
        if not path.is_file():
            raise StorageError(f"Stored file missing for key '{storage_key}'.")
        return path.read_bytes()

    def resolve_local_path(self, storage_key: str) -> Path:
        path = self._resolve_key(storage_key)
        if not path.is_file():
            raise StorageError(f"Stored file missing for key '{storage_key}'.")
        return path

    def delete(self, storage_key: str) -> None:
        path = self._resolve_key(storage_key)
        if path.is_file():
            path.unlink()

    def exists(self, storage_key: str) -> bool:
        try:
            return self._resolve_key(storage_key).is_file()
        except StorageError:
            return False
