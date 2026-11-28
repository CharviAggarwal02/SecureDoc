"""Qdrant client management, explicit collection setup/migration, and health checks."""

from __future__ import annotations

import argparse
import time
from typing import Any

from qdrant_client import QdrantClient, models

from config.logging import configure_logging, get_logger
from config.settings import Settings, get_settings
from core.exceptions import VectorStoreError

logger = get_logger("storage.qdrant")

PAYLOAD_INDEX_FIELDS: dict[str, models.PayloadSchemaType] = {
    "tenant_id": models.PayloadSchemaType.KEYWORD,
    "document_id": models.PayloadSchemaType.KEYWORD,
    "uploaded_by": models.PayloadSchemaType.KEYWORD,
    "access_groups": models.PayloadSchemaType.KEYWORD,
    "file_type": models.PayloadSchemaType.KEYWORD,
    "category": models.PayloadSchemaType.KEYWORD,
    "department": models.PayloadSchemaType.KEYWORD,
    "created_at": models.PayloadSchemaType.KEYWORD,
    "document_version": models.PayloadSchemaType.INTEGER,
}


def create_qdrant_client(settings: Settings) -> QdrantClient:
    """Create a QdrantClient from settings (supports URL, :memory:, or local path)."""
    url = settings.qdrant_url.strip()
    if url == ":memory:":
        return QdrantClient(location=":memory:")
    if url.startswith("local://"):
        return QdrantClient(path=url.removeprefix("local://"))
    return QdrantClient(
        url=url,
        api_key=settings.qdrant_api_key or None,
        timeout=settings.qdrant_timeout_seconds,
    )


def ensure_collection(client: QdrantClient, settings: Settings) -> dict[str, Any]:
    """Create or validate the SecureDoc Qdrant collection and payload indexes.

    Intended to be called from an explicit setup/migration command or admin setup action,
    not on every UI rerun.
    """
    name = settings.qdrant_collection
    expected_dim = settings.embedding_dimension

    try:
        exists = client.collection_exists(name)
        created = False
        if not exists:
            client.create_collection(
                collection_name=name,
                vectors_config={
                    "dense": models.VectorParams(
                        size=expected_dim,
                        distance=models.Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    "sparse": models.SparseVectorParams(
                        index=models.SparseIndexParams(on_disk=False)
                    )
                },
            )
            created = True
            logger.info("Created Qdrant collection '%s' (dense=%d, sparse=enabled)", name, expected_dim)
        else:
            info = client.get_collection(name)
            vectors_cfg = info.config.params.vectors
            if not isinstance(vectors_cfg, dict) or "dense" not in vectors_cfg:
                raise VectorStoreError(
                    f"Collection '{name}' is missing required named 'dense' vector configuration."
                )
            if vectors_cfg["dense"].size != expected_dim:
                raise VectorStoreError(
                    f"Collection '{name}' dense vector dimension is {vectors_cfg['dense'].size}, "
                    f"expected {expected_dim}."
                )
            sparse_cfg = info.config.params.sparse_vectors
            if not sparse_cfg or "sparse" not in sparse_cfg:
                raise VectorStoreError(
                    f"Collection '{name}' is missing required named 'sparse' vector configuration."
                )

        # Ensure payload indexes exist (skip harmlessly for in-memory client if unsupported)
        if settings.qdrant_url.strip() != ":memory:":
            for field_name, schema_type in PAYLOAD_INDEX_FIELDS.items():
                try:
                    client.create_payload_index(
                        collection_name=name,
                        field_name=field_name,
                        field_schema=schema_type,
                    )
                except Exception as exc:
                    logger.debug("Payload index check for %s: %s", field_name, exc)

        return {
            "collection": name,
            "created": created,
            "dense_dimension": expected_dim,
            "sparse_enabled": True,
        }
    except VectorStoreError:
        raise
    except Exception as exc:
        raise VectorStoreError(f"Failed to configure Qdrant collection '{name}': {exc}") from exc


def check_qdrant_health(client: QdrantClient, settings: Settings) -> dict[str, Any]:
    """Verify Qdrant connectivity and return collection diagnostics."""
    t0 = time.perf_counter()
    name = settings.qdrant_collection
    try:
        collections = client.get_collections()
        collection_names = [c.name for c in collections.collections]
        exists = name in collection_names
        points_count = 0
        dense_size = None
        sparse_enabled = False
        status = "ready"

        if exists:
            info = client.get_collection(name)
            points_count = info.points_count or 0
            vectors_cfg = info.config.params.vectors
            if isinstance(vectors_cfg, dict) and "dense" in vectors_cfg:
                dense_size = vectors_cfg["dense"].size
            sparse_cfg = info.config.params.sparse_vectors
            sparse_enabled = bool(sparse_cfg and "sparse" in sparse_cfg)
        else:
            status = "collection_missing"

        return {
            "connected": True,
            "status": status,
            "collection": name,
            "collection_exists": exists,
            "points_count": points_count,
            "dense_dimension": dense_size,
            "sparse_enabled": sparse_enabled,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        }
    except Exception as exc:
        return {
            "connected": False,
            "status": "unreachable",
            "collection": name,
            "collection_exists": False,
            "points_count": 0,
            "dense_dimension": None,
            "sparse_enabled": False,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            "error": str(exc),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="SecureDoc Qdrant setup and health CLI")
    parser.add_argument("command", choices=["setup", "health"], help="Operation to execute")
    args = parser.parse_args()

    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    client = create_qdrant_client(settings)

    if args.command == "setup":
        result = ensure_collection(client, settings)
        print(result)
    elif args.command == "health":
        result = check_qdrant_health(client, settings)
        print(result)
        if not result["connected"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
