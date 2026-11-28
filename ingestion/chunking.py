"""Structure-aware chunking preserving pages, headings, lists, and tables."""

from __future__ import annotations

import math
import re
from functools import lru_cache

from core.schemas.chunk import Chunk, ParsedRecord, SourceType
from core.schemas.document import Document
from ingestion.metadata import compute_content_hash, compute_deterministic_point_id

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@lru_cache(maxsize=1)
def _get_tiktoken_encoder():
    try:
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


def count_tokens(text: str) -> int:
    """Count tokens using tiktoken when available, falling back to word-based approximation."""
    if not text:
        return 0
    enc = _get_tiktoken_encoder()
    if enc is not None:
        return len(enc.encode(text))
    words = re.findall(r"\S+", text)
    return max(1, math.ceil(len(words) * 1.3))


def _is_markdown_table(block: str) -> bool:
    lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
    return len(lines) >= 2 and lines[0].startswith("|") and "---" in lines[1]


def _split_blocks(text: str) -> list[str]:
    """Split record text into logical paragraphs/lists/tables without breaking list items or tables."""
    blocks: list[str] = []
    current: list[str] = []
    in_table = False

    for line in text.splitlines():
        stripped = line.strip()
        is_table_line = stripped.startswith("|")

        if not stripped:
            if current:
                blocks.append("\n".join(current).strip())
                current.clear()
            in_table = False
            continue

        if is_table_line and not in_table and current:
            blocks.append("\n".join(current).strip())
            current.clear()
        elif not is_table_line and in_table and current:
            blocks.append("\n".join(current).strip())
            current.clear()

        in_table = is_table_line
        current.append(line)

    if current:
        blocks.append("\n".join(current).strip())
    return [b for b in blocks if b]


def _split_table_preserving_header(table_text: str, max_tokens: int) -> list[str]:
    """Split oversized Markdown tables while repeating the header row in every chunk."""
    lines = [ln.strip() for ln in table_text.splitlines() if ln.strip()]
    if len(lines) <= 2 or count_tokens(table_text) <= max_tokens:
        return [table_text]

    header = lines[:2]
    header_tokens = count_tokens("\n".join(header))
    chunks: list[str] = []
    rows_buf: list[str] = []

    for row in lines[2:]:
        candidate = "\n".join([*header, *rows_buf, row])
        if rows_buf and count_tokens(candidate) > max_tokens:
            chunks.append("\n".join([*header, *rows_buf]))
            rows_buf = [row]
        elif header_tokens + count_tokens(row) > max_tokens:
            # Extremely wide single row: emit cleanly with header
            if rows_buf:
                chunks.append("\n".join([*header, *rows_buf]))
                rows_buf = []
            chunks.append("\n".join([*header, row]))
        else:
            rows_buf.append(row)

    if rows_buf:
        chunks.append("\n".join([*header, *rows_buf]))
    return chunks


def _split_oversized_block(block: str, target_tokens: int, overlap_tokens: int, max_tokens: int) -> list[str]:
    """Split a large prose/list block cleanly on sentence or line boundaries."""
    if _is_markdown_table(block):
        return _split_table_preserving_header(block, max_tokens)

    units = [u.strip() for u in block.splitlines() if u.strip()]
    if len(units) <= 1:
        units = [s.strip() for s in _SENTENCE_SPLIT_RE.split(block) if s.strip()]

    # If still a single giant unit, fall back to word windows
    if len(units) <= 1 and count_tokens(block) > max_tokens:
        words = block.split()
        step = max(50, int(target_tokens * 0.7))
        ov = min(step // 2, int(overlap_tokens * 0.7))
        parts: list[str] = []
        idx = 0
        while idx < len(words):
            window = " ".join(words[idx : idx + step])
            parts.append(window)
            if idx + step >= len(words):
                break
            idx += max(1, step - ov)
        return parts

    segments: list[str] = []
    current: list[str] = []

    for unit in units:
        if count_tokens(unit) > max_tokens:
            if current:
                segments.append("\n".join(current))
                current.clear()
            segments.extend(_split_oversized_block(unit, target_tokens, overlap_tokens, max_tokens))
            continue

        candidate = "\n".join([*current, unit]) if current else unit
        if current and count_tokens(candidate) > target_tokens:
            segments.append("\n".join(current))
            # Keep bounded overlap from end of previous segment
            overlap_units: list[str] = []
            for prev_unit in reversed(current):
                tentative = "\n".join([prev_unit, *overlap_units])
                if count_tokens(tentative) <= overlap_tokens:
                    overlap_units.insert(0, prev_unit)
                else:
                    break
            current = [*overlap_units, unit]
        else:
            current.append(unit)

    if current:
        segments.append("\n".join(current))
    return segments


class StructureAwareChunker:
    """Chunk ParsedRecords while honoring page/section boundaries and tables."""

    def __init__(
        self,
        *,
        target_tokens: int = 600,
        overlap_tokens: int = 100,
        max_tokens: int = 1000,
    ) -> None:
        if overlap_tokens >= target_tokens:
            raise ValueError("overlap_tokens must be smaller than target_tokens")
        if target_tokens > max_tokens:
            raise ValueError("target_tokens must not exceed max_tokens")
        self.target_tokens = target_tokens
        self.overlap_tokens = overlap_tokens
        self.max_tokens = max_tokens

    def chunk_records(self, records: list[ParsedRecord], document: Document) -> list[Chunk]:
        """Convert cleaned ParsedRecords into deterministic, non-empty Chunks."""
        raw_chunks: list[tuple[str, ParsedRecord]] = []

        for record in records:
            text = record.text.strip()
            if not text:
                continue

            if record.source_type == SourceType.TABLE or _is_markdown_table(text):
                for part in _split_table_preserving_header(text, self.max_tokens):
                    if part.strip():
                        raw_chunks.append((part.strip(), record))
                continue

            blocks = _split_blocks(text)
            current_blocks: list[str] = []

            for block in blocks:
                if count_tokens(block) > self.max_tokens:
                    if current_blocks:
                        raw_chunks.append(("\n\n".join(current_blocks), record))
                        current_blocks.clear()
                    for part in _split_oversized_block(
                        block, self.target_tokens, self.overlap_tokens, self.max_tokens
                    ):
                        if part.strip():
                            raw_chunks.append((part.strip(), record))
                    continue

                candidate = "\n\n".join([*current_blocks, block]) if current_blocks else block
                if current_blocks and count_tokens(candidate) > self.target_tokens:
                    raw_chunks.append(("\n\n".join(current_blocks), record))
                    overlap_blocks = self._select_overlap_blocks(current_blocks)
                    if count_tokens("\n\n".join([*overlap_blocks, block])) <= self.max_tokens:
                        current_blocks = [*overlap_blocks, block]
                    else:
                        current_blocks = [block]
                else:
                    current_blocks.append(block)

            if current_blocks:
                raw_chunks.append(("\n\n".join(current_blocks), record))

        chunks: list[Chunk] = []
        cursor = 0
        for idx, (chunk_text, rec) in enumerate(raw_chunks):
            normalized = chunk_text.strip()
            if not normalized:
                continue
            chunk_id = compute_deterministic_point_id(
                document.document_id, document.version, idx
            )
            char_start = cursor
            char_end = cursor + len(normalized)
            cursor = char_end + 1
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    document_id=document.document_id,
                    tenant_id=document.tenant_id,
                    uploaded_by=document.uploaded_by,
                    filename=document.filename,
                    file_type=document.file_type,
                    document_version=document.version,
                    access_groups=list(document.access_groups),
                    chunk_index=idx,
                    text=normalized,
                    page_number=rec.page_number,
                    section_title=rec.section_title,
                    char_start=char_start,
                    char_end=char_end,
                    token_count=count_tokens(normalized),
                    content_hash=compute_content_hash(normalized),
                    source_type=rec.source_type,
                    category=document.category,
                    department=document.department,
                    created_at=document.created_at,
                )
            )
        return chunks

    def _select_overlap_blocks(self, blocks: list[str]) -> list[str]:
        if self.overlap_tokens <= 0:
            return []
        selected: list[str] = []
        for block in reversed(blocks):
            if _is_markdown_table(block):
                break
            tentative = "\n\n".join([block, *selected])
            if count_tokens(tentative) <= self.overlap_tokens:
                selected.insert(0, block)
            else:
                break
        return selected
