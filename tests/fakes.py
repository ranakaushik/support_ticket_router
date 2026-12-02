"""Test doubles that satisfy the service protocols without calling the Claude API."""

from types import SimpleNamespace
from typing import Any

from app.models.classification import Classification, ReplyCategory
from app.models.ticket import TicketContext


class FakeClassifier:
    """Returns a fixed classification, or raises the given exception."""

    def __init__(self, result: Classification | BaseException) -> None:
        self._result = result
        self.calls: list[tuple[str, str]] = []

    async def classify(self, subject: str, body: str) -> Classification:
        self.calls.append((subject, body))
        if isinstance(self._result, BaseException):
            raise self._result
        return self._result


class FakeReplyGenerator:
    """Echoes the category, or raises for categories listed in ``fail_for``."""

    def __init__(self, fail_for: frozenset[str] = frozenset()) -> None:
        self._fail_for = fail_for
        self.calls: list[tuple[str, TicketContext]] = []

    async def generate(self, category: ReplyCategory, ticket: TicketContext) -> str:
        self.calls.append((category, ticket))
        if category in self._fail_for:
            raise RuntimeError(f"LLM unavailable for {category}")
        return f"[{category}] Draft reply for {ticket.ticket_id}"


def claude_response(
    *,
    parsed_output: object = None,
    text: str | None = None,
    stop_reason: str = "end_turn",
    refusal_category: str | None = None,
) -> SimpleNamespace:
    """Build an object shaped like an Anthropic (Parsed)BetaMessage."""
    content: list[SimpleNamespace] = [SimpleNamespace(type="thinking", thinking="")]
    if text is not None:
        content.append(SimpleNamespace(type="text", text=text))
    return SimpleNamespace(
        content=content,
        parsed_output=parsed_output,
        stop_reason=stop_reason,
        stop_details=SimpleNamespace(category=refusal_category) if refusal_category else None,
    )


class FakeAnthropicClient:
    """Mimics ``AsyncAnthropic().beta.messages.{parse,create}`` and records each request."""

    def __init__(self, response: object) -> None:
        self._response = response
        self.requests: list[dict[str, Any]] = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(parse=self._call, create=self._call))

    async def _call(self, **kwargs: Any) -> object:
        self.requests.append(kwargs)
        if isinstance(self._response, BaseException):
            raise self._response
        return self._response


def gemini_response(
    *,
    parsed: object = None,
    text: str | None = None,
    finish_reason: str = "STOP",
    block_reason: str | None = None,
) -> SimpleNamespace:
    """Build an object shaped like google.genai GenerateContentResponse."""
    return SimpleNamespace(
        parsed=parsed,
        text=text,
        candidates=[SimpleNamespace(finish_reason=SimpleNamespace(value=finish_reason))],
        prompt_feedback=SimpleNamespace(block_reason=block_reason) if block_reason else None,
    )


class FakeGeminiClient:
    """Mimics ``genai.Client().aio.models.generate_content`` and records each request."""

    def __init__(self, response: object) -> None:
        self._response = response
        self.requests: list[dict[str, Any]] = []
        self.aio = SimpleNamespace(models=SimpleNamespace(generate_content=self._call))

    async def _call(self, **kwargs: Any) -> object:
        self.requests.append(kwargs)
        if isinstance(self._response, BaseException):
            raise self._response
        return self._response
