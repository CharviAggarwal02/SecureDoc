"""LLM provider abstraction and response contract."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class LLMResponse:
    """Normalized LLM generation output."""

    content: str
    model_name: str
    token_usage: dict[str, int] = field(default_factory=dict)


class LLMProvider(ABC):
    """Vendor-neutral interface for grounded answer generation."""

    model_name: str = "unknown"

    @abstractmethod
    def generate(self, *, system_prompt: str, user_prompt: str) -> LLMResponse:
        """Generate a completion given separate system instructions and user/evidence prompt."""
