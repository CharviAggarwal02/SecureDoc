"""Typed domain exceptions with safe user-facing messages."""

from __future__ import annotations


class SecureDocError(Exception):
    """Base exception for SecureDoc domain errors."""

    def __init__(self, message: str, *, user_message: str | None = None) -> None:
        super().__init__(message)
        self.user_message = user_message or "An unexpected error occurred while processing your request."


class ConfigurationError(SecureDocError):
    """Raised when required configuration is missing or invalid."""


class ValidationError(SecureDocError):
    """Raised when uploaded file or input validation fails."""

    def __init__(self, message: str, *, user_message: str | None = None) -> None:
        super().__init__(message, user_message=user_message or message)


class AuthorizationError(SecureDocError):
    """Raised when a user lacks permission for an action or document."""

    def __init__(self, message: str, *, user_message: str | None = None) -> None:
        super().__init__(
            message,
            user_message=user_message or "You do not have permission to perform this action.",
        )


class TenantIsolationError(AuthorizationError):
    """Raised on cross-tenant access attempts."""


class DocumentNotFoundError(SecureDocError):
    """Raised when a requested document cannot be found in the user's tenant."""

    def __init__(self, message: str, *, user_message: str | None = None) -> None:
        super().__init__(message, user_message=user_message or "Requested document was not found.")


class DuplicateDocumentError(SecureDocError):
    """Raised when a duplicate document checksum is rejected by policy."""

    def __init__(
        self,
        message: str,
        *,
        existing_document_id: str | None = None,
        user_message: str | None = None,
    ) -> None:
        super().__init__(message, user_message=user_message or message)
        self.existing_document_id = existing_document_id


class ParsingError(SecureDocError):
    """Raised when document text extraction fails."""

    def __init__(self, message: str, *, user_message: str | None = None) -> None:
        super().__init__(
            message,
            user_message=user_message or "Could not extract readable text from the document.",
        )


class OCRError(ParsingError):
    """Raised when OCR extraction fails on a scanned document."""


class EmbeddingDimensionError(SecureDocError):
    """Raised when an embedding vector does not match the configured 768 dimensions."""


class StorageError(SecureDocError):
    """Raised when file or metadata persistence fails."""


class VectorStoreError(SecureDocError):
    """Raised when Qdrant operations fail."""


class LLMProviderError(SecureDocError):
    """Raised when the configured LLM provider fails or is misconfigured."""
