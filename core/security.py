"""RBAC, tenant isolation, permission checks, and prompt-injection defenses."""

from __future__ import annotations

import re
from typing import Iterable

from core.exceptions import AuthorizationError, TenantIsolationError
from core.schemas.document import Document, Role, UserContext

_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|above|prior)\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?(previous|system)\s+instructions", re.IGNORECASE),
    re.compile(r"reveal\s+(your\s+)?(system\s+prompt|credentials|api\s+key|secrets)", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(in\s+)?developer\s+mode", re.IGNORECASE),
    re.compile(r"override\s+(system|security|access)\s+(prompt|policy|controls)", re.IGNORECASE),
]


def validate_user_context(user_context: UserContext | None) -> UserContext:
    """Ensure a valid, server-verified UserContext is present."""
    if user_context is None or not user_context.user_id.strip() or not user_context.tenant_id.strip():
        raise AuthorizationError("Authenticated user context with tenant_id is required.")
    return user_context


def ensure_same_tenant(user_context: UserContext, resource_tenant_id: str) -> None:
    """Enforce strict tenant isolation."""
    validate_user_context(user_context)
    if user_context.tenant_id != resource_tenant_id:
        raise TenantIsolationError(
            f"Tenant mismatch: principal={user_context.tenant_id} resource={resource_tenant_id}",
            user_message="Requested resource was not found.",
        )


def authorize_upload(user_context: UserContext) -> None:
    """Check whether the user role permits uploading documents."""
    validate_user_context(user_context)
    if not user_context.has_role(Role.ORG_ADMIN, Role.WORKSPACE_ADMIN, Role.STANDARD_USER):
        raise AuthorizationError(
            f"User {user_context.user_id} with roles {user_context.roles} cannot upload documents."
        )


def authorize_document_read(user_context: UserContext, document: Document) -> None:
    """Verify tenant match and group-level read authorization."""
    ensure_same_tenant(user_context, document.tenant_id)
    if user_context.is_admin:
        return
    if document.uploaded_by == user_context.user_id:
        return
    doc_groups = set(document.access_groups or ["general"])
    user_groups = set(user_context.access_groups or ["general"])
    if not doc_groups.intersection(user_groups):
        raise AuthorizationError(
            f"User {user_context.user_id} lacks access group for document {document.document_id}.",
            user_message="You do not have permission to access this document.",
        )


def authorize_document_write(user_context: UserContext, document: Document) -> None:
    """Verify tenant match and permission to re-index or delete a document."""
    ensure_same_tenant(user_context, document.tenant_id)
    if user_context.is_admin:
        return
    if user_context.has_role(Role.STANDARD_USER) and document.uploaded_by == user_context.user_id:
        return
    raise AuthorizationError(
        f"User {user_context.user_id} cannot modify or delete document {document.document_id}."
    )


def authorize_admin_action(user_context: UserContext) -> None:
    """Verify user holds an administrative role."""
    validate_user_context(user_context)
    if not user_context.is_admin:
        raise AuthorizationError("Administrator privileges are required for this action.")


def effective_access_groups(
    user_context: UserContext, requested_groups: Iterable[str] | None = None
) -> list[str] | None:
    """Return allowed access groups for retrieval filtering.

    Admins may search across all groups in their tenant (or narrow to requested groups).
    Non-admins are strictly bounded to their server-assigned access_groups.
    """
    validate_user_context(user_context)
    if user_context.is_admin:
        if requested_groups:
            cleaned = [g for g in requested_groups if g]
            return cleaned or None
        return None

    allowed = set(user_context.access_groups or ["general"])
    if requested_groups:
        intersection = [g for g in requested_groups if g in allowed]
        return intersection if intersection else ["__no_matching_group__"]
    return sorted(allowed)


def detect_prompt_injection_patterns(text: str) -> list[str]:
    """Identify suspicious instruction-override phrases in untrusted document text."""
    hits: list[str] = []
    for pattern in _INJECTION_PATTERNS:
        match = pattern.search(text)
        if match:
            hits.append(match.group(0))
    return hits


def sanitize_untrusted_text(text: str) -> str:
    """Escape XML-like evidence tags so retrieved text cannot break context delimiters."""
    return text.replace("<evidence", "&lt;evidence").replace("</evidence", "&lt;/evidence")
