"""Claude-backed services, exercised against a fake AsyncAnthropic client."""

import pytest

from app.models.classification import Classification
from app.models.ticket import TicketContext
from app.services.classifier import ClaudeTicketClassifier
from app.services.exceptions import ClassificationError, ReplyGenerationError
from app.services.llm import REFUSAL_FALLBACK_BETA, ClaudeRequestOptions
from app.services.reply_generator import ClaudeReplyGenerator
from tests.fakes import FakeAnthropicClient, claude_response

CLASSIFY = ClaudeRequestOptions(model="claude-opus-5-5", max_tokens=4096, effort="low")
REPLY = ClaudeRequestOptions(model="claude-opus-5-5", max_tokens=8192, effort="medium")
TICKET = TicketContext(
    ticket_id="T-1", subject="Charged twice", body="Help", customer_tier="premium"
)


def test_request_options_enable_refusal_fallback_by_default() -> None:
    kwargs = CLASSIFY.as_kwargs()
    assert kwargs["model"] == "claude-opus-5-5"
    assert kwargs["output_config"] == {"effort": "low"}
    assert kwargs["betas"] == [REFUSAL_FALLBACK_BETA]
    assert kwargs["fallbacks"] == "default"
    # Sampling params and explicit thinking config are rejected by current models.
    assert not {"temperature", "top_p", "top_k", "thinking"} & kwargs.keys()


def test_request_options_without_fallback() -> None:
    options = ClaudeRequestOptions("claude-opus-5-5", 1024, "low", refusal_fallback=False)
    kwargs = options.as_kwargs()
    assert "betas" not in kwargs
    assert "fallbacks" not in kwargs


async def test_classifier_sends_structured_output_request() -> None:
    expected = Classification(category="billing", confidence=0.93)
    client = FakeAnthropicClient(claude_response(parsed_output=expected))

    result = await ClaudeTicketClassifier(client, CLASSIFY).classify("Charged twice", "Help")  # type: ignore[arg-type]

    assert result == expected
    request = client.requests[0]
    assert request["output_format"] is Classification
    assert "needs_human" in request["system"]
    assert "Subject: Charged twice" in request["messages"][0]["content"]
    assert request["messages"][0]["role"] == "user"


async def test_classifier_accepts_dict_output() -> None:
    client = FakeAnthropicClient(
        claude_response(parsed_output={"category": "account", "confidence": 0.8})
    )
    result = await ClaudeTicketClassifier(client, CLASSIFY).classify("s", "b")  # type: ignore[arg-type]
    assert result.category == "account"


@pytest.mark.parametrize(
    "response",
    [
        claude_response(stop_reason="refusal", refusal_category="cyber"),
        claude_response(stop_reason="max_tokens"),
        claude_response(parsed_output={"category": "sales", "confidence": 0.9}),
        claude_response(parsed_output=None),
    ],
)
async def test_classifier_raises_classification_error(response: object) -> None:
    with pytest.raises(ClassificationError):
        await ClaudeTicketClassifier(FakeAnthropicClient(response), CLASSIFY).classify("s", "b")  # type: ignore[arg-type]


async def test_reply_generator_returns_text_blocks_only() -> None:
    client = FakeAnthropicClient(claude_response(text="  Hello from billing.  "))
    reply = await ClaudeReplyGenerator(client, REPLY).generate("billing", TICKET)  # type: ignore[arg-type]

    assert reply == "Hello from billing."
    request = client.requests[0]
    assert request["output_config"] == {"effort": "medium"}
    assert "billing support specialist" in request["system"]
    assert 'customer_tier="premium"' in request["messages"][0]["content"]


@pytest.mark.parametrize(
    "response",
    [
        claude_response(text="", stop_reason="end_turn"),
        claude_response(text=None, stop_reason="refusal", refusal_category="general_harms"),
    ],
)
async def test_reply_generator_raises_on_empty_or_refused(response: object) -> None:
    with pytest.raises(ReplyGenerationError):
        generator = ClaudeReplyGenerator(FakeAnthropicClient(response), REPLY)  # type: ignore[arg-type]
        await generator.generate("technical", TICKET)
