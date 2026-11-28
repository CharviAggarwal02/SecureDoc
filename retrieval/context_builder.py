"""Evidence context assembly with token budgets and prompt-injection delimiters."""

from __future__ import annotations

from dataclasses import dataclass, field

from core.schemas.retrieval import RetrievedChunk
from core.security import sanitize_untrusted_text
from ingestion.chunking import count_tokens


@dataclass
class BuiltContext:
    """Token-bounded evidence pack with source labels S1..Sn."""

    formatted_context: str
    selected_chunks: list[RetrievedChunk] = field(default_factory=list)
    source_map: dict[str, RetrievedChunk] = field(default_factory=dict)
    total_tokens: int = 0


class ContextBuilder:
    """Assemble delimited untrusted evidence blocks within a token budget."""

    def __init__(self, *, max_tokens: int = 4000, max_chunks: int = 6) -> None:
        self.max_tokens = max_tokens
        self.max_chunks = max_chunks

    def build(self, chunks: list[RetrievedChunk]) -> BuiltContext:
        if not chunks:
            return BuiltContext(formatted_context="", selected_chunks=[], source_map={}, total_tokens=0)

        blocks: list[str] = []
        selected: list[RetrievedChunk] = []
        source_map: dict[str, RetrievedChunk] = {}
        used_tokens = 0

        for idx, chunk in enumerate(chunks[: self.max_chunks], start=1):
            source_id = f"S{idx}"
            safe_text = sanitize_untrusted_text(chunk.text.strip())
            page_attr = str(chunk.page_number) if chunk.page_number is not None else "N/A"
            section_attr = (chunk.section_title or "N/A").replace('"', "'")
            filename_attr = chunk.filename.replace('"', "'")

            block = (
                f'<evidence source_id="{source_id}" chunk_id="{chunk.chunk_id}" '
                f'document_id="{chunk.document_id}" filename="{filename_attr}" '
                f'page="{page_attr}" section="{section_attr}">\n'
                f"{safe_text}\n"
                f"</evidence>"
            )
            block_tokens = count_tokens(block)
            if selected and used_tokens + block_tokens > self.max_tokens:
                break

            blocks.append(block)
            selected.append(chunk)
            source_map[source_id] = chunk
            used_tokens += block_tokens

        return BuiltContext(
            formatted_context="\n\n".join(blocks),
            selected_chunks=selected,
            source_map=source_map,
            total_tokens=used_tokens,
        )
