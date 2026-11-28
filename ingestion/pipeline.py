"""Deterministic, observable, retryable ingestion pipeline."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

from config.logging import correlation_context, get_logger
from config.settings import Settings
from core.exceptions import ParsingError, SecureDocError
from core.schemas.chunk import Chunk, ParsedRecord
from core.schemas.document import Document, IngestionJob, IngestionStage
from embeddings.base import DenseEmbedder, SparseEncoder, SparseVectorData
from ingestion.chunking import StructureAwareChunker
from ingestion.cleaning import clean_parsed_records
from ingestion.ocr.router import EasyOCREngine, OCRRouter
from ingestion.parsers.base import DocumentParser
from ingestion.parsers.docx_parser import DOCXParser
from ingestion.parsers.pdf_parser import PDFParser
from ingestion.parsers.text_parser import TextParser
from storage.vector_repository import VectorRepository

logger = get_logger("ingestion.pipeline")


@dataclass
class IngestionOutcome:
    """Summary returned by the ingestion pipeline."""

    document: Document
    job: IngestionJob
    chunks: list[Chunk] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class IngestionPipeline:
    """End-to-end document extraction, cleaning, chunking, embedding, and indexing."""

    def __init__(
        self,
        *,
        settings: Settings,
        dense_embedder: DenseEmbedder,
        sparse_encoder: SparseEncoder,
        vector_repository: VectorRepository,
        parsers: dict[str, DocumentParser] | None = None,
        stage_callback: Callable[[IngestionJob], None] | None = None,
    ) -> None:
        self.settings = settings
        self.dense_embedder = dense_embedder
        self.sparse_encoder = sparse_encoder
        self.vector_repository = vector_repository
        self.stage_callback = stage_callback

        ocr_router = OCRRouter(
            engine=EasyOCREngine(languages=settings.ocr_languages),
            enabled=settings.enable_ocr,
        )
        self.parsers: dict[str, DocumentParser] = parsers or {
            "pdf": PDFParser(
                ocr_router=ocr_router,
                min_text_chars_for_native=settings.ocr_min_text_chars,
            ),
            "docx": DOCXParser(),
            "txt": TextParser(),
            "md": TextParser(),
        }
        self.chunker = StructureAwareChunker(
            target_tokens=settings.chunk_target_tokens,
            overlap_tokens=settings.chunk_overlap_tokens,
            max_tokens=settings.chunk_max_tokens,
        )

    def _update_stage(self, job: IngestionJob, stage: IngestionStage, status: str = "running") -> None:
        job.stage = stage
        job.status = status
        if self.stage_callback:
            self.stage_callback(job)

    def run(self, document: Document, file_path: str, job: IngestionJob) -> IngestionOutcome:
        """Execute ingestion stages with bounded exponential backoff on transient failures."""
        start = time.perf_counter()
        with correlation_context(
            tenant_id=document.tenant_id,
            document_id=document.document_id,
            ingestion_job_id=job.job_id,
        ):
            job.attempt_count += 1
            try:
                # 1. Extract
                self._update_stage(job, IngestionStage.EXTRACTING)
                t0 = time.perf_counter()
                parser = self.parsers.get(document.file_type.lower())
                if parser is None:
                    raise ParsingError(f"No parser registered for file type '{document.file_type}'.")
                parsed: list[ParsedRecord] = parser.parse(file_path)
                parse_ms = (time.perf_counter() - t0) * 1000
                warnings = [w for rec in parsed for w in rec.warnings]
                logger.info("Parsed %d records in %.1f ms", len(parsed), parse_ms)

                # 2. Clean
                self._update_stage(job, IngestionStage.CLEANING)
                cleaned = clean_parsed_records(parsed)
                if not cleaned:
                    raise ParsingError("Document contains no usable text after cleaning.")

                # 3. Chunk
                self._update_stage(job, IngestionStage.CHUNKING)
                chunks = self.chunker.chunk_records(cleaned, document)
                if not chunks:
                    raise ParsingError("Chunking produced zero non-empty chunks.")
                total_tokens = sum(c.token_count for c in chunks)
                job.chunk_count = len(chunks)
                job.token_count = total_tokens
                logger.info("Generated %d chunks (%d tokens)", len(chunks), total_tokens)

                # 4. Embed (dense 768-D + sparse) with retries
                self._update_stage(job, IngestionStage.EMBEDDING)
                dense_vectors, sparse_vectors = self._embed_with_retry(chunks)

                # 5. Upsert & Verify
                self._update_stage(job, IngestionStage.INDEXING)
                self._upsert_with_retry(document, chunks, dense_vectors, sparse_vectors)

                self._update_stage(job, IngestionStage.VERIFYING)
                indexed_count = self.vector_repository.count_document_points(
                    tenant_id=document.tenant_id,
                    document_id=document.document_id,
                    version=document.version,
                )
                if indexed_count != len(chunks):
                    raise SecureDocError(
                        f"Verification mismatch: expected {len(chunks)} points, found {indexed_count}.",
                        user_message="Vector indexing verification failed; please retry ingestion.",
                    )

                job.warnings = warnings
                job.duration_ms = round((time.perf_counter() - start) * 1000, 2)
                self._update_stage(job, IngestionStage.COMPLETED, status="completed")
                return IngestionOutcome(
                    document=document,
                    job=job,
                    chunks=chunks,
                    warnings=warnings,
                )
            except Exception as exc:
                job.duration_ms = round((time.perf_counter() - start) * 1000, 2)
                job.error_message = (
                    exc.user_message if isinstance(exc, SecureDocError) else "Ingestion failed."
                )
                self._update_stage(job, IngestionStage.FAILED, status="failed")
                logger.exception("Ingestion failed for document %s", document.document_id)
                raise

    def _embed_with_retry(
        self, chunks: list[Chunk]
    ) -> tuple[list[list[float]], list[SparseVectorData]]:
        texts = [c.text for c in chunks]
        last_exc: Exception | None = None
        for attempt in range(1, self.settings.ingestion_max_retries + 1):
            try:
                t0 = time.perf_counter()
                dense = self.dense_embedder.embed_documents(texts)
                sparse = self.sparse_encoder.encode_documents(texts)
                logger.info(
                    "Embedded %d chunks in %.1f ms",
                    len(chunks),
                    (time.perf_counter() - t0) * 1000,
                )
                return dense, sparse
            except Exception as exc:
                last_exc = exc
                if attempt < self.settings.ingestion_max_retries:
                    time.sleep(min(2.0 ** (attempt - 1), 4.0))
        assert last_exc is not None
        raise last_exc

    def _upsert_with_retry(
        self,
        document: Document,
        chunks: list[Chunk],
        dense_vectors: list[list[float]],
        sparse_vectors: list[SparseVectorData],
    ) -> None:
        last_exc: Exception | None = None
        for attempt in range(1, self.settings.ingestion_max_retries + 1):
            try:
                # Remove partial points from previous failed attempt for this version before upsert
                self.vector_repository.delete_document_points(
                    tenant_id=document.tenant_id,
                    document_id=document.document_id,
                    version=document.version,
                )
                self.vector_repository.upsert_chunks(
                    document=document,
                    chunks=chunks,
                    dense_vectors=dense_vectors,
                    sparse_vectors=sparse_vectors,
                )
                return
            except Exception as exc:
                last_exc = exc
                if attempt < self.settings.ingestion_max_retries:
                    time.sleep(min(2.0 ** (attempt - 1), 4.0))
        assert last_exc is not None
        raise last_exc
