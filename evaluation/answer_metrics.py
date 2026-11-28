"""Answer grounding, citation correctness, and abstention metrics."""

from __future__ import annotations

from dataclasses import dataclass

from core.schemas.answer import AnswerResponse


@dataclass(frozen=True)
class AnswerEvalCase:
    """Ground-truth benchmark case for end-to-end grounded generation."""

    question: str
    expected_keywords: list[str]
    expected_sources: set[str]
    should_abstain: bool
    response: AnswerResponse


def citation_correctness(response: AnswerResponse, expected_sources: set[str]) -> float:
    """Fraction of emitted citations matching expected authoritative sources."""
    if not expected_sources:
        return 1.0 if not response.citations else 0.0
    if not response.citations:
        return 0.0
    cited_files = {c.filename for c in response.citations}
    valid = sum(1 for f in cited_files if f in expected_sources)
    return valid / len(cited_files)


def source_coverage(response: AnswerResponse, expected_sources: set[str]) -> float:
    """Fraction of expected authoritative sources covered by citations."""
    if not expected_sources:
        return 1.0
    cited_files = {c.filename for c in response.citations}
    return len(cited_files.intersection(expected_sources)) / len(expected_sources)


def abstention_accuracy(response: AnswerResponse, should_abstain: bool) -> float:
    return 1.0 if response.insufficient_evidence == should_abstain else 0.0


def keyword_fact_recall(response: AnswerResponse, expected_keywords: list[str]) -> float:
    if not expected_keywords:
        return 1.0
    lowered = response.answer.lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in lowered)
    return hits / len(expected_keywords)


def evaluate_answers(cases: list[AnswerEvalCase]) -> dict[str, float]:
    """Compute aggregated citation, abstention, and fact-coverage metrics."""
    if not cases:
        return {
            "citation_correctness": 0.0,
            "source_coverage": 0.0,
            "abstention_accuracy": 0.0,
            "fact_recall": 0.0,
        }

    n = len(cases)
    non_abstain = [c for c in cases if not c.should_abstain]
    return {
        "citation_correctness": round(
            sum(citation_correctness(c.response, c.expected_sources) for c in non_abstain)
            / max(1, len(non_abstain)),
            4,
        ),
        "source_coverage": round(
            sum(source_coverage(c.response, c.expected_sources) for c in non_abstain)
            / max(1, len(non_abstain)),
            4,
        ),
        "abstention_accuracy": round(
            sum(abstention_accuracy(c.response, c.should_abstain) for c in cases) / n,
            4,
        ),
        "fact_recall": round(
            sum(keyword_fact_recall(c.response, c.expected_keywords) for c in non_abstain)
            / max(1, len(non_abstain)),
            4,
        ),
    }
