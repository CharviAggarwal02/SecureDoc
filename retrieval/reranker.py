"""Optional reranker interface and baseline/cross-encoder implementations."""

from __future__ import annotations

from abc import ABC, abstractmethod

from core.schemas.retrieval import RetrievedChunk


class Reranker(ABC):
    """Contract for optional post-fusion candidate rerankers."""

    @abstractmethod
    def rerank(
        self, query: str, candidates: list[RetrievedChunk], top_k: int
    ) -> list[RetrievedChunk]:
        """Score and reorder retrieved chunks, returning at most top_k."""


class NoOpReranker(Reranker):
    """Baseline passthrough reranker preserving RRF ordering."""

    def rerank(
        self, query: str, candidates: list[RetrievedChunk], top_k: int
    ) -> list[RetrievedChunk]:
        return candidates[:top_k]


class CrossEncoderReranker(Reranker):
    """Optional sentence-transformers CrossEncoder reranker."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(
        self, query: str, candidates: list[RetrievedChunk], top_k: int
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []
        model = self._get_model()
        pairs = [(query, c.text) for c in candidates]
        scores = model.predict(pairs)
        rescored: list[RetrievedChunk] = []
        for chunk, score in zip(candidates, scores):
            val = float(score)
            rescored.append(chunk.model_copy(update={"rerank_score": val, "final_score": val}))
        rescored.sort(key=lambda c: c.final_score, reverse=True)
        return rescored[:top_k]
