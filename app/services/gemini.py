"""Gemini-backed classifier and reply generator (Google GenAI SDK)."""

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from google import genai
from google.genai import types
from langchain_core.prompts import ChatPromptTemplate

from app.config import Settings, ThinkingLevel
from app.models.classification import Classification, ReplyCategory
from app.models.ticket import TicketContext
from app.prompts.templates import (
    CLASSIFICATION_PROMPT,
    REPLY_PROMPTS,
    render_system_and_user,
)
from app.services.classifier import parse_classification
from app.services.exceptions import ClassificationError, ReplyGenerationError

logger = logging.getLogger(__name__)

# Finish reasons that mean the output is unusable.
_BLOCKED_FINISH_REASONS = frozenset(
    {"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "LANGUAGE", "OTHER"}
)


def create_gemini_client(settings: Settings) -> genai.Client:
    """Build the Gemini client. Without an explicit key the SDK reads GEMINI_API_KEY."""
    api_key = settings.gemini_api_key.get_secret_value() if settings.gemini_api_key else None
    if api_key is None:
        logger.warning(
            "gemini_api_key_not_set",
            extra={"detail": "GEMINI_API_KEY is not set; every ticket will be escalated."},
        )
    http_options = types.HttpOptions(
        timeout=int(settings.gemini_timeout_seconds * 1000),  # milliseconds
        retry_options=types.HttpRetryOptions(attempts=settings.gemini_max_retries + 1),
    )
    # A placeholder key lets the app start; calls then fail and escalate safely.
    return genai.Client(api_key=api_key or "missing-gemini-api-key", http_options=http_options)


@dataclass(frozen=True, slots=True)
class GeminiRequestOptions:
    model: str
    max_output_tokens: int
    thinking_level: ThinkingLevel | None = None

    def config(self, system: str, **extra: Any) -> types.GenerateContentConfig:
        # Temperature is left at the model default (recommended for Gemini 3.x).
        thinking = (
            types.ThinkingConfig(thinking_level=self.thinking_level.upper())
            if self.thinking_level
            else None
        )
        return types.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=self.max_output_tokens,
            thinking_config=thinking,
            **extra,
        )


def _finish_reason(response: Any) -> str | None:
    candidates = getattr(response, "candidates", None) or []
    reason = getattr(candidates[0], "finish_reason", None) if candidates else None
    return getattr(reason, "value", reason)


def _check_response(response: Any, error: type[Exception], what: str) -> None:
    feedback = getattr(response, "prompt_feedback", None)
    block_reason = getattr(feedback, "block_reason", None)
    if block_reason:
        raise error(f"{what} prompt was blocked ({getattr(block_reason, 'value', block_reason)})")
    reason = _finish_reason(response)
    if reason == "MAX_TOKENS":
        raise error(f"{what} output was truncated (MAX_TOKENS)")
    if reason in _BLOCKED_FINISH_REASONS:
        raise error(f"{what} output was blocked ({reason})")


class GeminiTicketClassifier:
    """Classifies tickets with Gemini structured output (JSON constrained to ``Classification``)."""

    def __init__(
        self,
        client: genai.Client,
        options: GeminiRequestOptions,
        prompt: ChatPromptTemplate = CLASSIFICATION_PROMPT,
    ) -> None:
        self._client = client
        self._options = options
        self._prompt = prompt

    async def classify(self, subject: str, body: str) -> Classification:
        system, user = render_system_and_user(self._prompt, subject=subject, body=body)
        response = await self._client.aio.models.generate_content(
            model=self._options.model,
            contents=user,
            config=self._options.config(
                system,
                response_mime_type="application/json",
                response_schema=Classification,
            ),
        )
        _check_response(response, ClassificationError, "Classifier")
        parsed = response.parsed if response.parsed is not None else response.text
        return parse_classification(parsed)


class GeminiReplyGenerator:
    """Renders the category's prompt template and asks Gemini for a plain-text draft."""

    def __init__(
        self,
        client: genai.Client,
        options: GeminiRequestOptions,
        prompts: Mapping[ReplyCategory, ChatPromptTemplate] = REPLY_PROMPTS,
    ) -> None:
        self._client = client
        self._options = options
        self._prompts = prompts

    async def generate(self, category: ReplyCategory, ticket: TicketContext) -> str:
        prompt = self._prompts.get(category)
        if prompt is None:
            raise ReplyGenerationError(f"No reply prompt configured for category {category!r}")
        system, user = render_system_and_user(prompt, **ticket.as_prompt_variables())
        response = await self._client.aio.models.generate_content(
            model=self._options.model,
            contents=user,
            config=self._options.config(system),
        )
        _check_response(response, ReplyGenerationError, "Reply")
        reply = (response.text or "").strip()
        if not reply:
            raise ReplyGenerationError(f"Empty reply generated for category {category!r}")
        return reply
