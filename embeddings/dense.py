"""Dense embedding adapters (768-D) and factory."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Iterable

import httpx

from config.logging import get_logger
from config.settings import Settings
from core.exceptions import ConfigurationError, EmbeddingDimensionError
from embeddings.base import DenseEmbedder

logger = get_logger("embeddings.dense")

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0.0:
        return vec
    return [x / norm for x in vec]


def _batched(items: list[str], batch_size: int) -> Iterable[list[str]]:
    for idx in range(0, len(items), batch_size):
        yield items[idx : idx + batch_size]


class SentenceTransformerDenseEmbedder(DenseEmbedder):
    """Local 768-D SentenceTransformer embedder (e.g. BAAI/bge-base-en-v1.5)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-base-en-v1.5",
        *,
        dimension: int = 768,
        model_version: str = "1.0",
        normalize: bool = True,
        batch_size: int = 32,
    ) -> None:
        self.model_id = model_name
        self.dimension = dimension
        self.model_version = model_version
        self.normalize = normalize
        self.batch_size = batch_size
        self._model = None

    def _get_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ConfigurationError(
                    "sentence-transformers is required for EMBEDDING_PROVIDER=sentence_transformers."
                ) from exc
            model = SentenceTransformer(self.model_id)
            actual_dim = model.get_sentence_embedding_dimension()
            if actual_dim != self.dimension:
                raise EmbeddingDimensionError(
                    f"Model '{self.model_id}' produces {actual_dim}-D vectors, expected {self.dimension}-D."
                )
            self._model = model
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        vectors = model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize,
            show_progress_bar=False,
        )
        return [self.validate_vector(vec.tolist()) for vec in vectors]

    def embed_query(self, text: str) -> list[float]:
        # BGE models benefit from standard retrieval instruction prefix on queries
        query_text = text
        if "bge-" in self.model_id.lower() and not text.startswith("Represent this sentence"):
            query_text = f"Represent this sentence for searching relevant passages: {text}"
        return self.embed_documents([query_text])[0]


class OpenAICompatibleDenseEmbedder(DenseEmbedder):
    """OpenAI-compatible /embeddings HTTP client enforcing 768-D output."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        dimension: int = 768,
        model_version: str = "1.0",
        batch_size: int = 32,
    ) -> None:
        if not api_key:
            raise ConfigurationError("EMBEDDING_API_KEY (or LLM_API_KEY) is required for OpenAI embeddings.")
        self.api_key = api_key
        self.model_id = model
        self.base_url = base_url.rstrip("/")
        self.dimension = dimension
        self.model_version = model_version
        self.batch_size = batch_size

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        results: list[list[float]] = []
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        with httpx.Client(timeout=30.0) as client:
            for batch in _batched(texts, self.batch_size):
                resp = client.post(
                    f"{self.base_url}/embeddings",
                    headers=headers,
                    json={"model": self.model_id, "input": batch, "dimensions": self.dimension},
                )
                resp.raise_for_status()
                data = sorted(resp.json()["data"], key=lambda item: item["index"])
                for item in data:
                    results.append(self.validate_vector(item["embedding"]))
        return results

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class GeminiDenseEmbedder(DenseEmbedder):
    """Google Gemini Embeddings API adapter (768-D)."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "text-embedding-004",
        dimension: int = 768,
        model_version: str = "1.0",
    ) -> None:
        if not api_key:
            raise ConfigurationError("EMBEDDING_API_KEY (or LLM_API_KEY) is required for Gemini embeddings.")
        self.api_key = api_key
        self.model_id = model
        self.dimension = dimension
        self.model_version = model_version

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        results: list[list[float]] = []
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_id}"
            f":embedContent?key={self.api_key}"
        )
        with httpx.Client(timeout=30.0) as client:
            for text in texts:
                resp = client.post(
                    url,
                    json={
                        "model": f"models/{self.model_id}",
                        "content": {"parts": [{"text": text}]},
                        "outputDimensionality": self.dimension,
                    },
                )
                resp.raise_for_status()
                values = resp.json()["embedding"]["values"]
                results.append(self.validate_vector(values))
        return results

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class OllamaDenseEmbedder(DenseEmbedder):
    """Local Ollama /api/embed adapter (e.g. nomic-embed-text, 768-D)."""

    def __init__(
        self,
        *,
        model: str = "nomic-embed-text",
        base_url: str = "http://localhost:11434",
        dimension: int = 768,
        model_version: str = "1.0",
        batch_size: int = 32,
    ) -> None:
        self.model_id = model
        self.base_url = base_url.rstrip("/")
        self.dimension = dimension
        self.model_version = model_version
        self.batch_size = batch_size

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        results: list[list[float]] = []
        with httpx.Client(timeout=30.0) as client:
            for batch in _batched(texts, self.batch_size):
                resp = client.post(
                    f"{self.base_url}/api/embed",
                    json={"model": self.model_id, "input": batch},
                )
                resp.raise_for_status()
                for vec in resp.json()["embeddings"]:
                    results.append(self.validate_vector(vec))
        return results

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class DeterministicHashDenseEmbedder(DenseEmbedder):
    """Offline deterministic 768-D n-gram projection embedder for unit/integration tests."""

    def __init__(self, *, dimension: int = 768, model_version: str = "hash-test-1.0") -> None:
        self.dimension = dimension
        self.model_id = "hash_test_768"
        self.model_version = model_version

    def _encode_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        tokens = _TOKEN_RE.findall(text.lower())
        features = list(tokens)
        features.extend(f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1))
        # Character 4-grams capture subword similarity
        cleaned = " ".join(tokens)
        features.extend(cleaned[i : i + 4] for i in range(max(0, len(cleaned) - 3)))

        if not features:
            vec[0] = 1.0
            return self.validate_vector(vec)

        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dimension
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign

        return self.validate_vector(_l2_normalize(vec))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._encode_one(text)


def create_dense_embedder(settings: Settings) -> DenseEmbedder:
    """Instantiate the configured 768-D dense embedder."""
    provider = settings.embedding_provider
    api_key = settings.embedding_api_key or settings.llm_api_key

    if provider == "sentence_transformers":
        return SentenceTransformerDenseEmbedder(
            model_name=settings.embedding_model,
            dimension=settings.embedding_dimension,
            model_version=settings.embedding_model_version,
            normalize=settings.embedding_normalize,
            batch_size=settings.embedding_batch_size,
        )
    if provider == "openai":
        return OpenAICompatibleDenseEmbedder(
            api_key=api_key,
            model=settings.embedding_model,
            base_url=settings.embedding_base_url or "https://api.openai.com/v1",
            dimension=settings.embedding_dimension,
            model_version=settings.embedding_model_version,
            batch_size=settings.embedding_batch_size,
        )
    if provider == "gemini":
        return GeminiDenseEmbedder(
            api_key=api_key,
            model=settings.embedding_model,
            dimension=settings.embedding_dimension,
            model_version=settings.embedding_model_version,
        )
    if provider == "ollama":
        return OllamaDenseEmbedder(
            model=settings.embedding_model,
            base_url=settings.embedding_base_url or "http://localhost:11434",
            dimension=settings.embedding_dimension,
            model_version=settings.embedding_model_version,
            batch_size=settings.embedding_batch_size,
        )
    if provider == "hash_test":
        return DeterministicHashDenseEmbedder(
            dimension=settings.embedding_dimension,
            model_version=settings.embedding_model_version,
        )
    raise ConfigurationError(f"Unsupported embedding_provider: {provider}")
