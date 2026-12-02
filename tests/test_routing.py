import math

import pytest

from app.graph.routing import (
    ACCOUNT_NODE,
    BILLING_NODE,
    ESCALATE_NODE,
    TECHNICAL_NODE,
    decide_route,
    select_next_node,
)
from app.graph.state import INVALID_CLASSIFICATION, KEYWORD_GUARD_TRIGGERED, LOW_CONFIDENCE
from app.services.keyword_guard import KeywordGuard
from tests.conftest import make_state


def _classified(category: str | None, confidence: float | None, **kwargs: str):  # type: ignore[no-untyped-def]
    state = make_state(**kwargs)
    state["category"] = category
    state["confidence"] = confidence
    return state


@pytest.mark.parametrize("category", ["billing", "technical", "account"])
def test_confident_classification_routes_to_category(
    keyword_guard: KeywordGuard, category: str
) -> None:
    decision = decide_route(_classified(category, 0.9), keyword_guard, 0.7)
    assert decision.route == category
    assert decision.history == ()


def test_threshold_boundary_is_inclusive(keyword_guard: KeywordGuard) -> None:
    assert decide_route(_classified("billing", 0.7), keyword_guard, 0.7).route == "billing"
    low = decide_route(_classified("billing", 0.6999), keyword_guard, 0.7)
    assert low.route == "needs_human"
    assert low.history == (LOW_CONFIDENCE,)


def test_keyword_guard_wins_over_full_confidence(keyword_guard: KeywordGuard) -> None:
    state = _classified("billing", 1.0, body="I will file a chargeback")
    decision = decide_route(state, keyword_guard, 0.7)
    assert decision.route == "needs_human"
    assert decision.history == (KEYWORD_GUARD_TRIGGERED,)


@pytest.mark.parametrize(
    ("category", "confidence"),
    [("sales", 0.95), (None, 0.95), ("billing", None), ("billing", math.nan), ("billing", 1.5)],
)
def test_invalid_classification_escalates(
    keyword_guard: KeywordGuard, category: str | None, confidence: float | None
) -> None:
    decision = decide_route(_classified(category, confidence), keyword_guard, 0.7)
    assert decision.route == "needs_human"
    assert decision.history == (INVALID_CLASSIFICATION,)


def test_model_needs_human_escalates_without_extra_history(keyword_guard: KeywordGuard) -> None:
    decision = decide_route(_classified("needs_human", 0.95), keyword_guard, 0.7)
    assert decision.route == "needs_human"
    assert decision.history == ()


@pytest.mark.parametrize(
    ("route", "node"),
    [
        ("billing", BILLING_NODE),
        ("technical", TECHNICAL_NODE),
        ("account", ACCOUNT_NODE),
        ("needs_human", ESCALATE_NODE),
        (None, ESCALATE_NODE),
        ("garbage", ESCALATE_NODE),
    ],
)
def test_select_next_node_fails_closed(route: str | None, node: str) -> None:
    state = make_state()
    state["route"] = route
    assert select_next_node(state) == node
