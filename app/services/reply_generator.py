"""Reply-draft generation service backed by Claude."""

from collections.abc import Mapping
from typing import Any, Protocol

from anthropic import AsyncAnthropic
from langchain_core.prompts import ChatPromptTemplate

from app.models.classification import ReplyCategory
from app.models.ticket import TicketContext
from app.prompts.templates import REPLY_PROMPTS, render_system_and_user
from app.services.exceptions import ReplyGenerationError
from app.services.llm import ClaudeRequestOptions


class ReplyGenerator(Protocol):
    """Anything that can draft a reply for a routed ticket."""

    async def generate(self, category: ReplyCategory, ticket: TicketContext) -> str: ...


class ClaudeReplyGenerator:
    """Renders the category's prompt template and asks Claude for a plain-text draft."""

    def __init__(
        self,
        client: AsyncAnthropic,
        options: ClaudeRequestOptions,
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
        response: Any = await self._client.beta.messages.create(
            **self._options.as_kwargs(),
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        if response.stop_reason == "refusal":
            raise ReplyGenerationError(f"Reply request was declined for category {category!r}")

        # Only text blocks form the reply (thinking / fallback blocks are skipped).
        reply = "".join(b.text for b in response.content if b.type == "text").strip()
        if not reply:
            raise ReplyGenerationError(f"Empty reply generated for category {category!r}")
        return reply
