"""Typed application settings loaded from environment variables and .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration for SecureDoc."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_env: Literal["development", "staging", "production", "test"] = "development"
    app_name: str = "SecureDoc"

    # Qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    qdrant_collection: str = "securedoc_chunks"
    qdrant_timeout_seconds: float = 15.0

    # Dense & Sparse Embeddings
    embedding_provider: Literal["sentence_transformers", "openai", "gemini", "ollama", "hash_test"] = (
        "sentence_transformers"
    )
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    embedding_dimension: int = Field(default=768, ge=1)
    embedding_model_version: str = "1.0"
    embedding_normalize: bool = True
    embedding_batch_size: int = Field(default=32, ge=1, le=256)
    embedding_api_key: str = ""
    embedding_base_url: str = ""

    sparse_encoder: Literal["bm25_hash"] = "bm25_hash"

    # LLM Generation
    llm_provider: Literal["extractive", "openai_compatible", "gemini", "ollama"] = "extractive"
    llm_model: str = "gpt-4o-mini"
    llm_api_key: str = ""
    llm_base_url: str = ""
    llm_timeout_seconds: float = 45.0
    llm_temperature: float = Field(default=0.1, ge=0.0, le=1.0)
    llm_max_tokens: int = Field(default=1024, ge=64, le=8192)

    # Storage
    upload_dir: Path = Path("./data/uploads")
    processed_dir: Path = Path("./data/processed")
    database_path: Path = Path("./data/securedoc.db")
    max_upload_size_mb: int = Field(default=50, ge=1, le=500)

    # Ingestion & Chunking
    chunk_target_tokens: int = Field(default=600, ge=100, le=2000)
    chunk_overlap_tokens: int = Field(default=100, ge=0, le=500)
    chunk_max_tokens: int = Field(default=1000, ge=200, le=4000)
    enable_ocr: bool = True
    ocr_min_text_chars: int = Field(default=40, ge=0)
    ocr_languages: list[str] = Field(default_factory=lambda: ["en"])
    ingestion_max_retries: int = Field(default=3, ge=1, le=10)

    # Retrieval
    dense_top_k: int = Field(default=20, ge=1, le=100)
    sparse_top_k: int = Field(default=20, ge=1, le=100)
    fused_top_k: int = Field(default=20, ge=1, le=100)
    final_context_k: int = Field(default=6, ge=1, le=30)
    context_token_budget: int = Field(default=4000, ge=500, le=32000)
    rrf_k: int = Field(default=60, ge=1)
    reranker_enabled: bool = False
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    min_retrieval_score: float = Field(default=0.005, ge=0.0)

    # Conversation
    conversation_history_limit: int = Field(default=6, ge=0, le=50)

    # Observability
    log_level: str = "INFO"
    log_json: bool = False

    @field_validator("embedding_dimension")
    @classmethod
    def validate_embedding_dimension(cls, value: int) -> int:
        if value != 768:
            raise ValueError(
                "EMBEDDING_DIMENSION must be 768 for this SecureDoc collection architecture."
            )
        return value

    @model_validator(mode="after")
    def validate_cross_fields(self) -> "Settings":
        if self.chunk_overlap_tokens >= self.chunk_target_tokens:
            raise ValueError("CHUNK_OVERLAP_TOKENS must be smaller than CHUNK_TARGET_TOKENS.")
        if self.chunk_target_tokens > self.chunk_max_tokens:
            raise ValueError("CHUNK_TARGET_TOKENS must not exceed CHUNK_MAX_TOKENS.")
        if self.llm_provider in {"openai_compatible", "gemini"} and not self.llm_api_key:
            if self.app_env == "production":
                raise ValueError(
                    f"LLM_API_KEY is required when LLM_PROVIDER={self.llm_provider!r}."
                )
        return self

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
