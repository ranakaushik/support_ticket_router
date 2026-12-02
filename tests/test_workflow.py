"""End-to-end graph tests covering the seven required scenarios (plus extras)."""

import itertools
import json

import pytest
from pydantic import ValidationError

from app.models.classification import Classification
from app.services.classifier import ClaudeTicketClassifier
from app.services.exceptions import ClassificationError
from app.services.llm import ClaudeRequestOptions
from tests.conftest import WorkflowFactory, make_state
from tests.fakes import (
    FakeAnthropicClient,
    FakeClassifier,
    FakeReplyGenerator,
    claude_response,
)

# --- Test 1-3: happy-path routing ---------------------------------------------------------

async def test_billing_ticket_routes_to_billing(make_workflow: WorkflowFactory) -> None:
    workflow = make_workflow(Classification(category="billing", confidence=0.92))
    result = await workflow.ainvoke(
        make_state("Double charged for my subscription", "I was charged twice this month.")
    )
    assert result["route"] == "billing"
    assert result["confidence"] == 0.92
    assert result["reply_draft"].startswith("[billing]")
    assert result["route_history"] == ["received", "classified:billing", "billing_reply_generated"]


async def test_technical_ticket_routes_to_technical(make_workflow: WorkflowFactory) -> None:
    workflow = make_workflow(Classification(category="technical", confidence=0.88))
    result = await workflow.ainvoke(make_state("API returns 500", "Every POST /orders fails."))
    assert result["route"] == "technical"
    assert result["reply_draft"].startswith("[technical]")
    assert result["route_history"][-1] == "technical_reply_generated"


async def test_account_ticket_routes_to_account(make_workflow: WorkflowFactory) -> None:
    workflow = make_workflow(Classification(category="account", confidence=0.95))
    result = await workflow.ainvoke(
        make_state("Can't log in", "Password reset email never arrives.")
    )
    assert result["route"] == "account"
    assert result["reply_draft"].startswith("[account]")
    assert result["route_history"][-1] == "account_reply_generated"


# --- Test 4: low confidence ----------------------------------------------------------------

async def test_low_confidence_escalates(make_workflow: WorkflowFactory) -> None:
    replies = FakeReplyGenerator()
    workflow = make_workflow(Classification(category="billing", confidence=0.55), replies)
    result = await workflow.ainvoke(make_state("Hmm", "Something about my plan?"))

    assert result["route"] == "needs_human"
    assert result["confidence"] == 0.55
    assert "requires review by a specialist" in result["reply_draft"]
    assert result["route_history"] == [
        "received",
        "classified:billing",
        "low_confidence_escalation",
        "escalated_to_human",
    ]
    assert replies.calls == []  # no billing reply generated


# --- Test 5: keyword guard -----------------------------------------------------------------

@pytest.mark.parametrize(
    "body",
    [
        "My lawyer says you owe me.",
        "I am initiating a chargeback with my bank.",
        "This is a formal GDPR request for my data.",
        "Please treat this as a legal notice.",
        "My attorney will contact you.",
        "I will take this to consumer court.",
    ],
)
async def test_keyword_guard_escalates_even_at_full_confidence(
    make_workflow: WorkflowFactory, body: str
) -> None:
    workflow = make_workflow(Classification(category="billing", confidence=1.0))
    result = await workflow.ainvoke(make_state("Refund", body))

    assert result["route"] == "needs_human"
    assert "keyword_guard_triggered" in result["route_history"]
    assert result["route_history"][-1] == "escalated_to_human"


async def test_keyword_guard_checks_subject_too(make_workflow: WorkflowFactory) -> None:
    workflow = make_workflow(Classification(category="account", confidence=0.99))
    result = await workflow.ainvoke(make_state("Legal Notice", "Please delete my profile."))
    assert result["route"] == "needs_human"


# --- Test 6: invalid classifier output -----------------------------------------------------

OPTIONS = ClaudeRequestOptions(model="claude-opus-5-5", max_tokens=4096, effort="low")


def _claude_classifier(response: object) -> ClaudeTicketClassifier:
    return ClaudeTicketClassifier(FakeAnthropicClient(response), OPTIONS)  # type: ignore[arg-type]


def _llm_classifier_returning(raw: object) -> ClaudeTicketClassifier:
    return _claude_classifier(claude_response(parsed_output=raw))


@pytest.mark.parametrize(
    "classifier",
    [
        FakeClassifier(ClassificationError("bad json")),
        FakeClassifier(TimeoutError("Claude API timed out")),
        FakeClassifier(RuntimeError("boom")),
        _llm_classifier_returning({"category": "sales", "confidence": 0.99}),  # invalid category
        _llm_classifier_returning({"category": "billing", "confidence": 1.7}),  # out of range
        _llm_classifier_returning({"category": "billing"}),  # missing field
        _llm_classifier_returning("this is not json"),  # parse failure
        _llm_classifier_returning(None),  # empty output
        _claude_classifier(claude_response(stop_reason="refusal", refusal_category="cyber")),
        _claude_classifier(claude_response(stop_reason="max_tokens")),
        _claude_classifier(ConnectionError("network down")),  # SDK/transport exception
    ],
    ids=[
        "classification-error",
        "timeout",
        "runtime-error",
        "invalid-category",
        "confidence-out-of-range",
        "missing-field",
        "non-json",
        "none",
        "refusal",
        "truncated",
        "api-error",
    ],
)
async def test_invalid_classifier_response_escalates(
    make_workflow: WorkflowFactory, classifier: object
) -> None:
    workflow = make_workflow(classifier)
    result = await workflow.ainvoke(make_state("Help", "Something is wrong"))

    assert result["route"] == "needs_human"
    assert result["confidence"] == 0.0
    assert result["route_history"] == [
        "received",
        "classification_failed",
        "classified:needs_human",
        "escalated_to_human",
    ]


async def test_llm_classifier_accepts_valid_json_string(make_workflow: WorkflowFactory) -> None:
    raw = json.dumps({"category": "technical", "confidence": 0.81})
    workflow = make_workflow(_llm_classifier_returning(raw))
    result = await workflow.ainvoke(make_state("Bug", "Crash on save"))
    assert result["route"] == "technical"


def test_classification_model_rejects_invalid_category() -> None:
    with pytest.raises(ValidationError):
        Classification.model_validate({"category": "sales", "confidence": 0.9})


# --- Test 7: route history accumulation ----------------------------------------------------

async def test_route_history_accumulates_across_nodes(make_workflow: WorkflowFactory) -> None:
    workflow = make_workflow(Classification(category="billing", confidence=0.99))

    steps: list[list[str]] = []
    stream = workflow.astream(make_state("Invoice", "Need a copy"), stream_mode="values")
    async for update in stream:
        steps.append(list(update["route_history"]))

    final = steps[-1]
    assert final == ["received", "classified:billing", "billing_reply_generated"]
    # Each snapshot is a prefix of the next: entries are appended, never overwritten.
    for earlier, later in itertools.pairwise(steps):
        assert later[: len(earlier)] == earlier


async def test_route_history_combines_guard_and_escalation(make_workflow: WorkflowFactory) -> None:
    workflow = make_workflow(Classification(category="billing", confidence=1.0))
    result = await workflow.ainvoke(make_state("Chargeback", "Filing a chargeback now"))
    assert result["route_history"] == [
        "received",
        "classified:billing",
        "keyword_guard_triggered",
        "escalated_to_human",
    ]


# --- Resilience: reply generation failure --------------------------------------------------

async def test_reply_generation_failure_uses_fallback(make_workflow: WorkflowFactory) -> None:
    replies = FakeReplyGenerator(fail_for=frozenset({"technical"}))
    workflow = make_workflow(Classification(category="technical", confidence=0.9), replies)
    result = await workflow.ainvoke(make_state("Bug", "App crashes", customer_tier="premium"))

    assert result["route"] == "technical"
    assert "technical team" in result["reply_draft"]
    assert "premium customer" in result["reply_draft"]
    assert result["route_history"][-1] == "technical_reply_fallback"
