# SecureDoc — Enterprise AI Assistant

SecureDoc is a modular enterprise document intelligence platform built with Streamlit, Qdrant hybrid search (768-dimensional dense vectors + sparse lexical vectors), structure-aware ingestion, RBAC/tenant isolation, and grounded citation-backed answer generation.

## Architecture

- `app.py` & `ui/` — Thin Streamlit UI calling application services (`Overview`, `Document Library & Upload`, `Enterprise Chat`, `Admin & Diagnostics`).
- `config/` — Typed `pydantic-settings` configuration and secret-redacting structured logging with correlation IDs.
- `core/` — Shared Pydantic schemas, domain exceptions, RBAC/tenant isolation, and prompt-injection defenses.
- `ingestion/` — Magic-byte upload validation, PyMuPDF/python-docx/Markdown/TXT parsers, EasyOCR adapter router, conservative text cleaning, structure-aware chunking, and deterministic UUIDv5 point IDs.
- `embeddings/` — 768-D dense embedder adapters (`sentence_transformers`, `openai`, `gemini`, `ollama`, `hash_test`) and deterministic BM25 hashed sparse encoder.
- `storage/` — Qdrant setup/health CLI, hybrid search repository, UUID-keyed local file storage, and SQLite metadata repositories.
- `retrieval/` — Query normalization, follow-up contextualization, hybrid RRF retrieval, optional reranking, and token-budgeted untrusted evidence packing.
- `generation/` — Vendor-neutral LLM provider adapters (`extractive`, `openai_compatible`, `gemini`, `ollama`) and grounded `AnswerService`.
- `services/` — `DocumentService`, `IngestionService`, `RetrievalService`, `ChatService`, `FeedbackService`.
- `evaluation/` — Retrieval (`Recall@K`, `Precision@K`, `MRR`, `nDCG@K`) and answer grounding metrics.

## Local Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
docker compose up -d

# Explicitly initialize the Qdrant collection (768-D dense + sparse + payload indexes)
python -m storage.qdrant_client setup

# Launch Streamlit UI
streamlit run app.py
```

## Testing

```bash
pytest
```
