"""Gemini-backed services, exercised against a fake google-genai client."""

import pytest

from app.config import Settings
from app.models.classification import Classification
from app.models.ticket import TicketContext
from app.services.exceptions import ClassificationError, ReplyGenerationError
from app.services.gemini import (
    GeminiReplyGenerator,
    GeminiRequestOptions,
    GeminiTicketClassifier,
)
from tests.fakes import FakeGeminiClient, gemini_response

CLASSIFY = GeminiRequestOptions(
    model="gemini-3.8-flash", max_output_tokens=4096, thinking_level="low"
)
REPLY = GeminiRequestOptions(model="gemini-3.8-flash", max_output_tokens=8192)
TICKET = TicketContext(
    ticket_id="T-1", subject="Charged twice", body="Help", customer_tier="premium"
)


def _classifier(response: object) -> tuple[GeminiTicketClassifier, FakeGeminiClient]:
    client = FakeGeminiClient(response)
    return GeminiTicketClassifier(client, CLASSIFY), client  # type: ignore[arg-type]


def test_defaults_use_gemini() -> None:
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.llm_provider == "gemini"
    assert settings.active_model == "gemini-3.5-flash-lite"


def test_request_config() -> None:
    config = CLASSIFY.config("SYSTEM", response_mime_type="application/json")
    assert config.system_instruction == "SYSTEM"
    assert config.thinking_config is not None
    assert config.thinking_config.thinking_level.value == "LOW"  # type: ignore[union-attr]
    assert config.temperature is None
    assert REPLY.config("S").thinking_config is None


async def test_classifier_sends_structured_output_request() -> None:
    expected = Classification(category="billing", confidence=0.93)
    classifier, client = _classifier(gemini_response(parsed=expected))

    assert await classifier.classify("Charged twice", "Help") == expected
    request = client.requests[0]
    assert request["model"] == "gemini-3.8-flash"
    assert "Subject: Charged twice" in request["contents"]
    assert request["config"].response_schema is Classification
    assert request["config"].response_mime_type == "application/json"
    assert "needs_human" in request["config"].system_instruction


async def test_classifier_falls_back_to_text_json() -> None:
    classifier, _ = _classifier(
        gemini_response(text='{"category": "technical", "confidence": 0.8}')
    )
    assert (await classifier.classify("s", "b")).category == "technical"


@pytest.mark.parametrize(
    "response",
    [
        gemini_response(block_reason="SAFETY"),
        gemini_response(finish_reason="MAX_TOKENS", text='{"category": "bil'),
        gemini_response(finish_reason="SAFETY"),
        gemini_response(parsed={"category": "sales", "confidence": 0.9}),
        gemini_response(text="not json"),
        gemini_response(),
    ],
    ids=["prompt-blocked", "truncated", "safety", "bad-category", "non-json", "empty"],
)
async def test_classifier_raises_classification_error(response: object) -> None:
    classifier, _ = _classifier(response)
    with pytest.raises(ClassificationError):
        await classifier.classify("s", "b")


async def test_reply_generator_returns_text() -> None:
    client = FakeGeminiClient(gemini_response(text="  Hello from billing.  "))
    generator = GeminiReplyGenerator(client, REPLY)  # type: ignore[arg-type]

    assert await generator.generate("billing", TICKET) == "Hello from billing."
    request = client.requests[0]
    assert "billing support specialist" in request["config"].system_instruction
    assert 'customer_tier="premium"' in request["contents"]


@pytest.mark.parametrize(
    "response",
    [gemini_response(text=""), gemini_response(finish_reason="SAFETY", text="partial")],
)
async def test_reply_generator_raises_on_empty_or_blocked(response: object) -> None:
    generator = GeminiReplyGenerator(FakeGeminiClient(response), REPLY)  # type: ignore[arg-type]
    with pytest.raises(ReplyGenerationError):
        await generator.generate("technical", TICKET)
