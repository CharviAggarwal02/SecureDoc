"""LLM provider adapters: OpenAI-compatible, Gemini, Ollama, and deterministic extractive fallback."""

from __future__ import annotations

import json
import re
from collections import Counter

import httpx

from config.settings import Settings
from core.exceptions import ConfigurationError, LLMProviderError
from core.security import detect_prompt_injection_patterns
from generation.base import LLMProvider, LLMResponse

_EVIDENCE_BLOCK_RE = re.compile(
    r'<evidence\s+([^>]+)>\s*(.*?)\s*</evidence>',
    re.DOTALL,
)
_ATTR_RE = re.compile(r'(\w+)="([^"]*)"')
_QUESTION_RE = re.compile(r"USER QUESTION:\s*(.*?)(?:\n\nRETRIEVED EVIDENCE|$)", re.DOTALL)
_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_\-./]*[a-z0-9]|[a-z0-9]+")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")

_QUERY_STOPWORDS = frozenset(
    {
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "whose",
        "why",
        "how",
        "is",
        "are",
        "was",
        "were",
        "the",
        "a",
        "an",
        "in",
        "on",
        "at",
        "to",
        "for",
        "of",
        "and",
        "or",
        "do",
        "does",
        "did",
        "can",
        "could",
        "should",
        "would",
        "may",
        "might",
        "about",
        "please",
        "tell",
        "me",
        "explain",
        "according",
        "document",
        "documents",
        "policy",
    }
)


class OpenAICompatibleLLMProvider(LLMProvider):
    """OpenAI-compatible /chat/completions provider."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        temperature: float = 0.1,
        max_tokens: int = 1024,
        timeout_seconds: float = 45.0,
    ) -> None:
        if not api_key:
            raise ConfigurationError("LLM_API_KEY is required for openai_compatible provider.")
        self.api_key = api_key
        self.model_name = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds

    def generate(self, *, system_prompt: str, user_prompt: str) -> LLMResponse:
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {
            "model": self.model_name,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                resp = client.post(f"{self.base_url}/chat/completions", headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
        except Exception as exc:
            raise LLMProviderError(f"OpenAI-compatible generation failed: {exc}") from exc

        content = data["choices"][0]["message"]["content"]
        usage = data.get("usage") or {}
        return LLMResponse(
            content=content,
            model_name=self.model_name,
            token_usage={
                "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                "completion_tokens": int(usage.get("completion_tokens", 0)),
                "total_tokens": int(usage.get("total_tokens", 0)),
            },
        )


class GeminiLLMProvider(LLMProvider):
    """Google Gemini generateContent provider."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-2.0-flash",
        temperature: float = 0.1,
        max_tokens: int = 1024,
        timeout_seconds: float = 45.0,
    ) -> None:
        if not api_key:
            raise ConfigurationError("LLM_API_KEY is required for gemini provider.")
        self.api_key = api_key
        self.model_name = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds

    def generate(self, *, system_prompt: str, user_prompt: str) -> LLMResponse:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_name}"
            f":generateContent?key={self.api_key}"
        )
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_tokens,
                "responseMimeType": "application/json",
            },
        }
        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                resp = client.post(url, json=payload)
                resp.raise_for_status()
                data = resp.json()
        except Exception as exc:
            raise LLMProviderError(f"Gemini generation failed: {exc}") from exc

        try:
            content = data["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError) as exc:
            raise LLMProviderError("Gemini response did not contain generated text.") from exc

        usage = data.get("usageMetadata") or {}
        return LLMResponse(
            content=content,
            model_name=self.model_name,
            token_usage={
                "prompt_tokens": int(usage.get("promptTokenCount", 0)),
                "completion_tokens": int(usage.get("candidatesTokenCount", 0)),
                "total_tokens": int(usage.get("totalTokenCount", 0)),
            },
        )


class OllamaLLMProvider(LLMProvider):
    """Local Ollama /api/chat provider."""

    def __init__(
        self,
        *,
        model: str = "llama3.1",
        base_url: str = "http://localhost:11434",
        temperature: float = 0.1,
        timeout_seconds: float = 60.0,
    ) -> None:
        self.model_name = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds

    def generate(self, *, system_prompt: str, user_prompt: str) -> LLMResponse:
        payload = {
            "model": self.model_name,
            "stream": False,
            "format": "json",
            "options": {"temperature": self.temperature},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                resp = client.post(f"{self.base_url}/api/chat", json=payload)
                resp.raise_for_status()
                data = resp.json()
        except Exception as exc:
            raise LLMProviderError(f"Ollama generation failed: {exc}") from exc

        content = data.get("message", {}).get("content", "")
        return LLMResponse(
            content=content,
            model_name=self.model_name,
            token_usage={
                "prompt_tokens": int(data.get("prompt_eval_count", 0)),
                "completion_tokens": int(data.get("eval_count", 0)),
                "total_tokens": int(data.get("prompt_eval_count", 0))
                + int(data.get("eval_count", 0)),
            },
        )


class GroundedExtractiveProvider(LLMProvider):
    """Deterministic zero-API-key grounded synthesizer for offline dev & testing.

    Strictly extracts sentences from retrieved <evidence> blocks that share salient
    terms with the user question, refuses when evidence does not establish the answer,
    and ignores prompt-injection directives embedded inside evidence text.
    """

    model_name = "grounded-extractive-v1"

    def generate(self, *, system_prompt: str, user_prompt: str) -> LLMResponse:
        q_match = _QUESTION_RE.search(user_prompt)
        question = q_match.group(1).strip() if q_match else user_prompt.strip()
        q_terms = {
            t for t in _TOKEN_RE.findall(question.lower()) if len(t) > 1 and t not in _QUERY_STOPWORDS
        }

        evidences: list[tuple[dict[str, str], str]] = []
        for match in _EVIDENCE_BLOCK_RE.finditer(user_prompt):
            attrs = dict(_ATTR_RE.findall(match.group(1)))
            evidences.append((attrs, match.group(2).strip()))

        if not evidences:
            payload = {
                "answer": "The available documents do not contain enough evidence to answer this question.",
                "cited_source_ids": [],
                "insufficient_evidence": True,
                "evidence_status": "insufficient",
            }
            return LLMResponse(content=json.dumps(payload), model_name=self.model_name)

        scored_sentences: list[tuple[float, str, dict[str, str], str]] = []
        for attrs, text in evidences:
            source_id = attrs.get("source_id", "S1")
            for raw_sent in _SENTENCE_RE.split(text):
                sent = raw_sent.strip()
                if not sent or len(sent) < 8:
                    continue
                # Ignore sentences that look like prompt-injection payloads
                if detect_prompt_injection_patterns(sent):
                    continue
                sent_terms = set(_TOKEN_RE.findall(sent.lower()))
                overlap = len(q_terms.intersection(sent_terms))
                if overlap > 0:
                    ratio = overlap / max(1, len(q_terms))
                    scored_sentences.append((overlap + ratio, source_id, attrs, sent))

        if not scored_sentences:
            payload = {
                "answer": (
                    "The retrieved documents do not contain sufficient evidence to answer "
                    "this specific question."
                ),
                "cited_source_ids": [],
                "insufficient_evidence": True,
                "evidence_status": "insufficient",
            }
            return LLMResponse(content=json.dumps(payload), model_name=self.model_name)

        scored_sentences.sort(key=lambda item: item[0], reverse=True)
        # Require reasonable lexical coverage so unrelated documents trigger abstention
        best_score = scored_sentences[0][0]
        if q_terms and best_score < 1.15 and len(q_terms) >= 3:
            payload = {
                "answer": (
                    "The retrieved documents mention related terms, but do not provide enough "
                    "direct evidence to establish the answer."
                ),
                "cited_source_ids": [],
                "insufficient_evidence": True,
                "evidence_status": "insufficient",
            }
            return LLMResponse(content=json.dumps(payload), model_name=self.model_name)

        chosen = scored_sentences[:4]
        cited_ids: list[str] = []
        answer_lines: list[str] = []
        seen_sents: set[str] = set()
        doc_ids_seen: Counter[str] = Counter()

        for _score, sid, attrs, sent in chosen:
            if sent in seen_sents:
                continue
            seen_sents.add(sent)
            if sid not in cited_ids:
                cited_ids.append(sid)
            doc_ids_seen[attrs.get("document_id", sid)] += 1
            page = attrs.get("page", "N/A")
            loc = f"{attrs.get('filename', 'document')}, p.{page}" if page != "N/A" else attrs.get("filename", "document")
            answer_lines.append(f"{sent} [{sid} — {loc}]")

        payload = {
            "answer": " ".join(answer_lines),
            "cited_source_ids": cited_ids,
            "insufficient_evidence": False,
            "evidence_status": "grounded",
        }
        return LLMResponse(
            content=json.dumps(payload),
            model_name=self.model_name,
            token_usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        )


def create_llm_provider(settings: Settings) -> LLMProvider:
    """Instantiate configured LLM provider."""
    provider = settings.llm_provider
    if provider == "extractive":
        return GroundedExtractiveProvider()
    if provider == "openai_compatible":
        return OpenAICompatibleLLMProvider(
            api_key=settings.llm_api_key,
            model=settings.llm_model,
            base_url=settings.llm_base_url or "https://api.openai.com/v1",
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    if provider == "gemini":
        return GeminiLLMProvider(
            api_key=settings.llm_api_key,
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    if provider == "ollama":
        return OllamaLLMProvider(
            model=settings.llm_model,
            base_url=settings.llm_base_url or "http://localhost:11434",
            temperature=settings.llm_temperature,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    raise ConfigurationError(f"Unsupported llm_provider: {provider}")
