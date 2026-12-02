"""Ticket classification service backed by Claude structured outputs."""

from typing import Any, Protocol

from anthropic import AsyncAnthropic
from langchain_core.prompts import ChatPromptTemplate
from pydantic import ValidationError

from app.models.classification import Classification
from app.prompts.templates import CLASSIFICATION_PROMPT, render_system_and_user
from app.services.exceptions import ClassificationError
from app.services.llm import ClaudeRequestOptions


class TicketClassifier(Protocol):
    """Anything that can turn a ticket into a validated ``Classification``."""

    async def classify(self, subject: str, body: str) -> Classification: ...


def parse_classification(raw: object) -> Classification:
    """Validate whatever the model produced; raise ``ClassificationError`` on any problem."""
    if isinstance(raw, Classification):
        return raw
    if raw is None:
        raise ClassificationError("Classifier returned no output")
    try:
        if isinstance(raw, str | bytes):
            return Classification.model_validate_json(raw)
        return Classification.model_validate(raw)
    except ValidationError as exc:
        raise ClassificationError(f"Invalid classifier output: {exc.errors()}") from exc


class ClaudeTicketClassifier:
    """Classifies tickets with ``client.beta.messages.parse(output_format=Classification)``.

    Structured outputs constrain the response to the ``Classification`` JSON schema;
    the parsed result is re-validated so range checks (0 <= confidence <= 1) always apply.
    """

    def __init__(
        self,
        client: AsyncAnthropic,
        options: ClaudeRequestOptions,
        prompt: ChatPromptTemplate = CLASSIFICATION_PROMPT,
    ) -> None:
        self._client = client
        self._options = options
        self._prompt = prompt

    async def classify(self, subject: str, body: str) -> Classification:
        system, user = render_system_and_user(self._prompt, subject=subject, body=body)
        response: Any = await self._client.beta.messages.parse(
            **self._options.as_kwargs(),
            system=system,
            messages=[{"role": "user", "content": user}],
            output_format=Classification,
        )
        if response.stop_reason == "refusal":
            category = getattr(response.stop_details, "category", None)
            raise ClassificationError(f"Classifier request was declined (category={category})")
        if response.stop_reason == "max_tokens":
            raise ClassificationError("Classifier output was truncated (max_tokens)")
        return parse_classification(response.parsed_output)
