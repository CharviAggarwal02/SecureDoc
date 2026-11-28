"""Grounded answer service with structured citation mapping and abstention handling."""

from __future__ import annotations

import json
import re
import time

from config.logging import get_logger
from config.settings import Settings
from core.schemas.answer import AnswerResponse, ChatMessage, Citation
from core.schemas.retrieval import RetrievalResult, RetrievedChunk
from generation.base import LLMProvider
from generation.prompts import GROUNDED_SYSTEM_PROMPT, build_grounded_user_prompt
from retrieval.context_builder import ContextBuilder

logger = get_logger("generation.answer_service")

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)
_INLINE_SID_RE = re.compile(r"\[(S\d+)\b")


def _extract_excerpt(text: str, max_len: int = 240) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 3].rstrip() + "..."


class AnswerService:
    """Generates grounded, cited answers or explicit insufficient-evidence abstentions."""

    def __init__(
        self,
        *,
        settings: Settings,
        llm_provider: LLMProvider,
        context_builder: ContextBuilder | None = None,
    ) -> None:
        self.settings = settings
        self.llm_provider = llm_provider
        self.context_builder = context_builder or ContextBuilder(
            max_tokens=settings.context_token_budget,
            max_chunks=settings.final_context_k,
        )

    def generate_answer(
        self,
        *,
        question: str,
        retrieval_result: RetrievalResult,
        conversation_history: list[ChatMessage] | None = None,
    ) -> AnswerResponse:
        t0 = time.perf_counter()

        usable_chunks = [
            c
            for c in retrieval_result.chunks
            if c.final_score >= self.settings.min_retrieval_score or c.rrf_score >= self.settings.min_retrieval_score
        ]
        if not usable_chunks:
            return AnswerResponse(
                answer=(
                    "The available documents in your workspace do not contain sufficient "
                    "evidence to answer this question."
                ),
                citations=[],
                insufficient_evidence=True,
                evidence_status="insufficient",
                retrieved_chunks=retrieval_result.chunks,
                model_name=self.llm_provider.model_name,
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            )

        built = self.context_builder.build(usable_chunks)
        user_prompt = build_grounded_user_prompt(
            question=question,
            formatted_evidence=built.formatted_context,
            conversation_history=conversation_history,
        )

        llm_resp = self.llm_provider.generate(
            system_prompt=GROUNDED_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )
        parsed = self._parse_llm_json(llm_resp.content)

        answer_text = str(parsed.get("answer", "")).strip()
        insufficient = bool(parsed.get("insufficient_evidence", False))
        evidence_status = str(parsed.get("evidence_status") or ("insufficient" if insufficient else "grounded"))
        if insufficient:
            evidence_status = "insufficient"

        cited_ids = [str(s).strip() for s in (parsed.get("cited_source_ids") or []) if str(s).strip()]
        if not cited_ids and answer_text:
            cited_ids = list(dict.fromkeys(_INLINE_SID_RE.findall(answer_text)))

        citations: list[Citation] = []
        if not insufficient:
            if not cited_ids and built.selected_chunks:
                # Never leave a non-abstaining answer without verifiable source links
                cited_ids = ["S1"]
            for sid in cited_ids:
                chunk: RetrievedChunk | None = built.source_map.get(sid)
                if chunk is None:
                    continue
                citations.append(
                    Citation(
                        chunk_id=chunk.chunk_id,
                        document_id=chunk.document_id,
                        filename=chunk.filename,
                        page_number=chunk.page_number,
                        section_title=chunk.section_title,
                        excerpt=_extract_excerpt(chunk.text),
                        score=chunk.final_score,
                    )
                )

        if not answer_text:
            insufficient = True
            evidence_status = "insufficient"
            answer_text = "The available documents do not establish a supported answer."

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        logger.info(
            "Answer generated: status=%s citations=%d latency_ms=%.1f",
            evidence_status,
            len(citations),
            latency_ms,
        )
        return AnswerResponse(
            answer=answer_text,
            citations=citations,
            insufficient_evidence=insufficient,
            evidence_status=evidence_status,
            retrieved_chunks=built.selected_chunks,
            model_name=llm_resp.model_name,
            latency_ms=latency_ms,
            token_usage=llm_resp.token_usage,
        )

    @staticmethod
    def _parse_llm_json(raw_content: str) -> dict:
        text = raw_content.strip()
        try:
            loaded = json.loads(text)
            if isinstance(loaded, dict):
                return loaded
        except json.JSONDecodeError:
            pass

        match = _JSON_BLOCK_RE.search(text)
        if match:
            try:
                loaded = json.loads(match.group(0))
                if isinstance(loaded, dict):
                    return loaded
            except json.JSONDecodeError:
                pass

        return {
            "answer": text,
            "cited_source_ids": [],
            "insufficient_evidence": False,
            "evidence_status": "partial",
        }
