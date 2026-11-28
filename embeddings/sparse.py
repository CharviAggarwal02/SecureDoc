"""Sparse lexical vector encoder for Qdrant sparse-vector indexing."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

from config.settings import Settings
from embeddings.base import SparseEncoder, SparseVectorData

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "will",
        "with",
    }
)

# Capture full identifiers (e.g. POL-2026-04, SOC2_TYPE2, v1.2) as well as words
_IDENT_RE = re.compile(r"[a-z0-9][a-z0-9_\-./]*[a-z0-9]|[a-z0-9]+")
_SUBTOKEN_RE = re.compile(r"[a-z0-9]+")


def _stable_index(term: str) -> int:
    digest = hashlib.blake2b(term.encode("utf-8"), digest_size=4).digest()
    # Positive 31-bit integer index compatible with Qdrant SparseVector
    return (int.from_bytes(digest, "big") & 0x7FFFFFFE) + 1


def tokenize_lexical(text: str) -> list[str]:
    """Extract normalized lexical terms while preserving codes, IDs, dates, and acronyms."""
    lowered = text.lower()
    raw_matches = _IDENT_RE.findall(lowered)
    terms: list[str] = []

    for tok in raw_matches:
        cleaned = tok.strip("._-/")
        if not cleaned or cleaned in _STOPWORDS:
            continue
        terms.append(cleaned)
        # Also emit sub-parts for hyphenated/slashed codes so both exact and partial matches work
        if any(sep in cleaned for sep in ("-", "_", "/", ".")):
            for sub in _SUBTOKEN_RE.findall(cleaned):
                if sub and sub not in _STOPWORDS and sub != cleaned:
                    terms.append(sub)

    return terms


class BM25HashSparseEncoder(SparseEncoder):
    """Deterministic BM25-weighted hashed sparse encoder compatible with Qdrant."""

    encoder_id = "bm25_hash_v1"

    def __init__(self, *, k1: float = 1.5, b: float = 0.75, avgdl: float = 120.0) -> None:
        self.k1 = k1
        self.b = b
        self.avgdl = avgdl

    def encode_documents(self, texts: list[str]) -> list[SparseVectorData]:
        return [self._encode_doc(t) for t in texts]

    def encode_query(self, text: str) -> SparseVectorData:
        terms = tokenize_lexical(text)
        if not terms:
            return SparseVectorData(indices=[], values=[])

        counts = Counter(terms)
        weights: dict[int, float] = {}
        for term, tf in counts.items():
            idx = _stable_index(term)
            # Boost exact multi-character / alphanumeric identifiers (codes, policy IDs)
            is_code = any(ch.isdigit() for ch in term) or "-" in term or "_" in term
            weight = (1.0 + math.log1p(tf)) * (1.5 if is_code else 1.0)
            weights[idx] = weights.get(idx, 0.0) + weight

        sorted_items = sorted(weights.items(), key=lambda kv: kv[0])
        return SparseVectorData(
            indices=[k for k, _ in sorted_items],
            values=[round(v, 6) for _, v in sorted_items],
        )

    def _encode_doc(self, text: str) -> SparseVectorData:
        terms = tokenize_lexical(text)
        if not terms:
            return SparseVectorData(indices=[], values=[])

        dl = len(terms)
        counts = Counter(terms)
        weights: dict[int, float] = {}
        denom_norm = self.k1 * (1.0 - self.b + self.b * (dl / max(1.0, self.avgdl)))

        for term, tf in counts.items():
            idx = _stable_index(term)
            tf_weight = (tf * (self.k1 + 1.0)) / (tf + denom_norm)
            is_code = any(ch.isdigit() for ch in term) or "-" in term or "_" in term
            weight = tf_weight * (1.35 if is_code else 1.0)
            weights[idx] = weights.get(idx, 0.0) + weight

        sorted_items = sorted(weights.items(), key=lambda kv: kv[0])
        return SparseVectorData(
            indices=[k for k, _ in sorted_items],
            values=[round(v, 6) for _, v in sorted_items],
        )


def create_sparse_encoder(settings: Settings) -> SparseEncoder:
    """Instantiate configured sparse encoder."""
    if settings.sparse_encoder == "bm25_hash":
        return BM25HashSparseEncoder()
    raise ValueError(f"Unsupported sparse_encoder: {settings.sparse_encoder}")
