"""Dense and sparse embedding factories and interfaces."""

from embeddings.base import DenseEmbedder, SparseEncoder, SparseVectorData
from embeddings.dense import (
    DeterministicHashDenseEmbedder,
    SentenceTransformerDenseEmbedder,
    create_dense_embedder,
)
from embeddings.sparse import BM25HashSparseEncoder, create_sparse_encoder, tokenize_lexical

__all__ = [
    "BM25HashSparseEncoder",
    "DenseEmbedder",
    "DeterministicHashDenseEmbedder",
    "SentenceTransformerDenseEmbedder",
    "SparseEncoder",
    "SparseVectorData",
    "create_dense_embedder",
    "create_sparse_encoder",
    "tokenize_lexical",
]
