"""Routing policy: pure functions that decide where a classified ticket goes."""

import math
from dataclasses import dataclass
from typing import Final

from app.graph.state import (
    INVALID_CLASSIFICATION,
    KEYWORD_GUARD_TRIGGERED,
    LOW_CONFIDENCE,
    TicketState,
)
from app.models.classification import NEEDS_HUMAN, VALID_CATEGORIES, Category
from app.services.keyword_guard import KeywordGuard

# Graph node names.
CLASSIFY_NODE: Final = "classify_node"
ROUTING_NODE: Final = "routing_decision"
BILLING_NODE: Final = "billing_node"
TECHNICAL_NODE: Final = "technical_node"
ACCOUNT_NODE: Final = "account_node"
ESCALATE_NODE: Final = "escalate_node"

ROUTE_TO_NODE: Final[dict[str, str]] = {
    "billing": BILLING_NODE,
    "technical": TECHNICAL_NODE,
    "account": ACCOUNT_NODE,
    NEEDS_HUMAN: ESCALATE_NODE,
}


@dataclass(frozen=True, slots=True)
class RouteDecision:
    route: Category
    history: tuple[str, ...] = ()
    reason: str = "classified"


def decide_route(state: TicketState, guard: KeywordGuard, threshold: float) -> RouteDecision:
    """Apply the routing rules in priority order.

    1. Keyword guard  -> needs_human, regardless of model output or confidence.
    2. Invalid output -> needs_human (unknown category, missing/NaN/out-of-range confidence).
    3. Model says needs_human (includes classifier failures) -> needs_human.
    4. Low confidence (< threshold) -> needs_human.
    5. Otherwise route to the classified category.
    """
    if guard.is_triggered(state["subject"], state["body"]):
        return RouteDecision(NEEDS_HUMAN, (KEYWORD_GUARD_TRIGGERED,), "keyword_guard")

    category = state.get("category")
    confidence = state.get("confidence")

    if (
        category not in VALID_CATEGORIES
        or confidence is None
        or math.isnan(confidence)
        or not 0.0 <= confidence <= 1.0
    ):
        return RouteDecision(NEEDS_HUMAN, (INVALID_CLASSIFICATION,), "invalid_classification")

    if category == NEEDS_HUMAN:
        return RouteDecision(NEEDS_HUMAN, (), "classified_needs_human")

    if confidence < threshold:
        return RouteDecision(NEEDS_HUMAN, (LOW_CONFIDENCE,), "low_confidence")

    return RouteDecision(category)  # type: ignore[arg-type]  # narrowed by VALID_CATEGORIES


def select_next_node(state: TicketState) -> str:
    """Conditional-edge function: map the decided route to a node (fail closed to escalation)."""
    return ROUTE_TO_NODE.get(state.get("route") or NEEDS_HUMAN, ESCALATE_NODE)
