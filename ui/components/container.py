"""Application dependency container cached via Streamlit cache_resource."""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st
from qdrant_client import QdrantClient

from config.logging import configure_logging
from config.settings import Settings, get_settings
from embeddings.base import DenseEmbedder, SparseEncoder
from embeddings.dense import create_dense_embedder
from embeddings.sparse import create_sparse_encoder
from generation.answer_service import AnswerService
from generation.provider import create_llm_provider
from ingestion.pipeline import IngestionPipeline
from retrieval.hybrid_search import HybridRetriever
from services.chat_service import ChatService
from services.document_service import DocumentService
from services.feedback_service import FeedbackService
from services.ingestion_service import IngestionService
from services.retrieval_service import RetrievalService
from storage.file_storage import LocalFileStorage
from storage.qdrant_client import create_qdrant_client
from storage.repositories.audit_repo import AuditRepository
from storage.repositories.base import DatabaseManager
from storage.repositories.conversation_repo import ConversationRepository
from storage.repositories.document_repo import DocumentRepository
from storage.repositories.feedback_repo import FeedbackRepository
from storage.vector_repository import VectorRepository


@dataclass
class AppContainer:
    """Wires modular services without embedding logic inside Streamlit pages."""

    settings: Settings
    db: DatabaseManager
    qdrant_client: QdrantClient
    dense_embedder: DenseEmbedder
    sparse_encoder: SparseEncoder
    vector_repository: VectorRepository
    document_service: DocumentService
    ingestion_service: IngestionService
    retrieval_service: RetrievalService
    chat_service: ChatService
    feedback_service: FeedbackService


def build_app_container(settings: Settings | None = None) -> AppContainer:
    """Build full application service graph (usable by Streamlit, FastAPI, and tests)."""
    cfg = settings or get_settings()
    configure_logging(cfg.log_level, cfg.log_json)

    db = DatabaseManager(cfg.database_path)
    doc_repo = DocumentRepository(db)
    conv_repo = ConversationRepository(db)
    feedback_repo = FeedbackRepository(db)
    audit_repo = AuditRepository(db)

    file_storage = LocalFileStorage(cfg.upload_dir)
    qdrant_client = create_qdrant_client(cfg)
    vector_repo = VectorRepository(qdrant_client, cfg)

    dense_embedder = create_dense_embedder(cfg)
    sparse_encoder = create_sparse_encoder(cfg)

    pipeline = IngestionPipeline(
        settings=cfg,
        dense_embedder=dense_embedder,
        sparse_encoder=sparse_encoder,
        vector_repository=vector_repo,
    )
    ingestion_service = IngestionService(
        pipeline=pipeline,
        document_repo=doc_repo,
        audit_repo=audit_repo,
        file_storage=file_storage,
    )
    document_service = DocumentService(
        settings=cfg,
        document_repo=doc_repo,
        audit_repo=audit_repo,
        file_storage=file_storage,
        vector_repository=vector_repo,
        ingestion_service=ingestion_service,
    )

    retriever = HybridRetriever(
        settings=cfg,
        dense_embedder=dense_embedder,
        sparse_encoder=sparse_encoder,
        vector_repository=vector_repo,
    )
    retrieval_service = RetrievalService(retriever=retriever, audit_repo=audit_repo)

    llm_provider = create_llm_provider(cfg)
    answer_service = AnswerService(settings=cfg, llm_provider=llm_provider)

    chat_service = ChatService(
        settings=cfg,
        conversation_repo=conv_repo,
        retrieval_service=retrieval_service,
        answer_service=answer_service,
    )
    feedback_service = FeedbackService(
        settings=cfg,
        qdrant_client=qdrant_client,
        feedback_repo=feedback_repo,
        conversation_repo=conv_repo,
        document_repo=doc_repo,
        audit_repo=audit_repo,
    )

    return AppContainer(
        settings=cfg,
        db=db,
        qdrant_client=qdrant_client,
        dense_embedder=dense_embedder,
        sparse_encoder=sparse_encoder,
        vector_repository=vector_repo,
        document_service=document_service,
        ingestion_service=ingestion_service,
        retrieval_service=retrieval_service,
        chat_service=chat_service,
        feedback_service=feedback_service,
    )


@st.cache_resource(show_spinner="Initializing SecureDoc services...")
def get_app_container() -> AppContainer:
    """Cached singleton container across Streamlit reruns."""
    return build_app_container()
