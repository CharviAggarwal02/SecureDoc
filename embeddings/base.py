"""Dense and sparse embedding abstractions."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

from core.exceptions import EmbeddingDimensionError


@dataclass(frozen=True)
class SparseVectorData:
    """Qdrant-compatible sparse vector representation."""

    indices: list[int]
    values: list[float]


class DenseEmbedder(ABC):
    """Abstract dense embedding provider enforcing exact vector dimensionality."""

    dimension: int = 768
    model_id: str = "unknown"
    model_version: str = "1.0"

    def validate_vector(self, vector: list[float]) -> list[float]:
        """Verify vector has exact expected dimension and finite values without padding/truncation."""
        if len(vector) != self.dimension:
            raise EmbeddingDimensionError(
                f"Expected {self.dimension}-D embedding from {self.model_id}, got {len(vector)}-D.",
                user_message="Embedding configuration mismatch detected.",
            )
        if not all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in vector):
            raise EmbeddingDimensionError(
                f"Embedding from {self.model_id} contains non-finite values."
            )
        return [float(v) for v in vector]

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of document chunk texts."""

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """Embed a single user search query."""


class SparseEncoder(ABC):
    """Abstract sparse lexical encoder for Qdrant sparse vectors."""

    encoder_id: str = "unknown"

    @abstractmethod
    def encode_documents(self, texts: list[str]) -> list[SparseVectorData]:
        """Encode a batch of chunk texts into sparse vectors."""

    @abstractmethod
    def encode_query(self, text: str) -> SparseVectorData:
        """Encode a user search query into a sparse vector."""
