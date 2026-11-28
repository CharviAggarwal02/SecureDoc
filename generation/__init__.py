"""Grounded answer generation interfaces, prompts, providers, and answer service."""

from generation.answer_service import AnswerService
from generation.base import LLMProvider, LLMResponse
from generation.prompts import GROUNDED_SYSTEM_PROMPT, build_grounded_user_prompt
from generation.provider import (
    GeminiLLMProvider,
    GroundedExtractiveProvider,
    OllamaLLMProvider,
    OpenAICompatibleLLMProvider,
    create_llm_provider,
)

__all__ = [
    "AnswerService",
    "GROUNDED_SYSTEM_PROMPT",
    "GeminiLLMProvider",
    "GroundedExtractiveProvider",
    "LLMProvider",
    "LLMResponse",
    "OllamaLLMProvider",
    "OpenAICompatibleLLMProvider",
    "build_grounded_user_prompt",
    "create_llm_provider",
]
