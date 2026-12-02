"""Claude client factory and per-call request options."""

import logging
import os
from dataclasses import dataclass
from typing import Any, Final

from anthropic import AsyncAnthropic

from app.config import Effort, Settings

REFUSAL_FALLBACK_BETA: Final = "server-side-fallback-2026-07-01"

logger = logging.getLogger(__name__)


def create_anthropic_client(settings: Settings) -> AsyncAnthropic:
    """Build the async Claude client.

    With no explicit key the SDK resolves credentials itself
    (ANTHROPIC_API_KEY -> ANTHROPIC_AUTH_TOKEN -> `ant auth login` profile).
    """
    api_key = settings.anthropic_api_key.get_secret_value() if settings.anthropic_api_key else None
    kwargs: dict[str, Any] = {
        "timeout": settings.anthropic_timeout_seconds,
        "max_retries": settings.anthropic_max_retries,
    }
    if api_key:
        kwargs["api_key"] = api_key
    elif not os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        logger.warning(
            "anthropic_api_key_not_set",
            extra={
                "detail": "ANTHROPIC_API_KEY is not set; relying on an `ant auth login` profile. "
                "If none exists, every ticket will be escalated to needs_human."
            },
        )
    return AsyncAnthropic(**kwargs)


@dataclass(frozen=True, slots=True)
class ClaudeRequestOptions:
    """Request parameters shared by every call of one kind (classify / reply)."""

    model: str
    max_tokens: int
    effort: Effort
    refusal_fallback: bool = True

    def as_kwargs(self) -> dict[str, Any]:
        # Thinking is left at the model default (adaptive); depth is controlled via effort.
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "output_config": {"effort": self.effort},
        }
        if self.refusal_fallback:
            kwargs["betas"] = [REFUSAL_FALLBACK_BETA]
            kwargs["fallbacks"] = "default"
        return kwargs
