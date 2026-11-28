"""Conservative text cleaning and normalization preserving meaning, tables, and numbers."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

from core.schemas.chunk import ParsedRecord

_HYPHEN_BREAK_RE = re.compile(r"([a-z])-\n([a-z])")
_TRAILING_SPACE_RE = re.compile(r"[ \t]+\n")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")


def clean_text(text: str, *, preserve_alignment: bool = False) -> str:
    """Apply conservative normalization without destroying punctuation, lists, or tables."""
    if not text:
        return ""

    # Normalize Unicode compatibility forms and line endings
    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    # Remove zero-width / non-breaking artifacts while keeping standard whitespace
    normalized = normalized.replace("\u200b", "").replace("\ufeff", "").replace("\xa0", " ")

    # Repair hyphenated line wraps only between lowercase words
    normalized = _HYPHEN_BREAK_RE.sub(r"\1\2", normalized)
    normalized = _TRAILING_SPACE_RE.sub("\n", normalized)
    if not preserve_alignment:
        # Collapse runs of spaces on non-table lines
        cleaned_lines: list[str] = []
        for line in normalized.split("\n"):
            if line.lstrip().startswith("|"):
                cleaned_lines.append(line.strip())
            else:
                cleaned_lines.append(_MULTI_SPACE_RE.sub(" ", line).rstrip())
        normalized = "\n".join(cleaned_lines)

    normalized = _MULTI_NEWLINE_RE.sub("\n\n", normalized)
    return normalized.strip()


def _detect_repeated_edge_lines(records: list[ParsedRecord]) -> set[str]:
    """Identify identical first/last lines appearing across >=3 pages (headers/footers)."""
    paged = [r for r in records if r.page_number is not None and r.text.strip()]
    if len(paged) < 3:
        return set()

    edge_counts: Counter[str] = Counter()
    for rec in paged:
        lines = [ln.strip() for ln in rec.text.splitlines() if ln.strip()]
        if not lines:
            continue
        candidates = {lines[0]}
        if len(lines) > 1:
            candidates.add(lines[-1])
        for cand in candidates:
            if len(cand) <= 80 and not cand.startswith("#"):
                edge_counts[cand] += 1

    threshold = max(3, int(len(paged) * 0.6))
    return {line for line, count in edge_counts.items() if count >= threshold}


def clean_parsed_records(records: list[ParsedRecord]) -> list[ParsedRecord]:
    """Clean extracted records and remove reliably repeated headers/footers."""
    repeated_edges = _detect_repeated_edge_lines(records)
    cleaned_records: list[ParsedRecord] = []

    for rec in records:
        text = clean_text(rec.text)
        if repeated_edges and rec.page_number is not None:
            lines = text.splitlines()
            if lines and lines[0].strip() in repeated_edges:
                lines = lines[1:]
            if lines and lines[-1].strip() in repeated_edges:
                lines = lines[:-1]
            text = "\n".join(lines).strip()

        if not text:
            continue
        cleaned_records.append(rec.model_copy(update={"text": text}))

    return cleaned_records
