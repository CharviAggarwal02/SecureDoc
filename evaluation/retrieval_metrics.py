"""Retrieval quality metrics: Recall@K, Precision@K, MRR, and nDCG."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class RetrievalEvalCase:
    """Single ground-truth retrieval benchmark item."""

    query: str
    relevant_doc_names: set[str]
    retrieved_doc_names: list[str]


def recall_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 1.0
    top = set(retrieved[:k])
    return len(top.intersection(relevant)) / len(relevant)


def precision_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    top = retrieved[:k]
    if not top:
        return 0.0
    hits = sum(1 for item in top if item in relevant)
    return hits / len(top)


def reciprocal_rank(retrieved: Sequence[str], relevant: set[str]) -> float:
    for idx, item in enumerate(retrieved, start=1):
        if item in relevant:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant or k <= 0:
        return 0.0
    dcg = 0.0
    for idx, item in enumerate(retrieved[:k], start=1):
        rel = 1.0 if item in relevant else 0.0
        if rel > 0:
            dcg += rel / math.log2(idx + 1)

    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_retrieval(cases: list[RetrievalEvalCase], k: int = 5) -> dict[str, float]:
    """Compute averaged Recall@K, Precision@K, MRR, and nDCG@K over benchmark cases."""
    if not cases:
        return {"recall_at_k": 0.0, "precision_at_k": 0.0, "mrr": 0.0, "ndcg_at_k": 0.0}

    n = len(cases)
    return {
        "recall_at_k": round(sum(recall_at_k(c.retrieved_doc_names, c.relevant_doc_names, k) for c in cases) / n, 4),
        "precision_at_k": round(sum(precision_at_k(c.retrieved_doc_names, c.relevant_doc_names, k) for c in cases) / n, 4),
        "mrr": round(sum(reciprocal_rank(c.retrieved_doc_names, c.relevant_doc_names) for c in cases) / n, 4),
        "ndcg_at_k": round(sum(ndcg_at_k(c.retrieved_doc_names, c.relevant_doc_names, k) for c in cases) / n, 4),
    }
