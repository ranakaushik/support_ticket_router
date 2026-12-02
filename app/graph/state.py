"""LangGraph state definition and the ``route_history`` reducer."""

from typing import Annotated, Final, TypedDict

# Route-history event names.
RECEIVED: Final = "received"
CLASSIFICATION_FAILED: Final = "classification_failed"
KEYWORD_GUARD_TRIGGERED: Final = "keyword_guard_triggered"
LOW_CONFIDENCE: Final = "low_confidence_escalation"
INVALID_CLASSIFICATION: Final = "invalid_classification"
ESCALATED_TO_HUMAN: Final = "escalated_to_human"


def classified(category: str) -> str:
    return f"classified:{category}"


def reply_generated(category: str) -> str:
    return f"{category}_reply_generated"


def reply_fallback(category: str) -> str:
    return f"{category}_reply_fallback"


def append_history(existing: list[str] | None, new: list[str] | None) -> list[str]:
    """Reducer for ``route_history``: append, never overwrite.

    >>> append_history(["received"], ["classified:billing"])
    ['received', 'classified:billing']
    """
    return [*(existing or []), *(new or [])]


class TicketState(TypedDict):
    """State that flows through the triage graph."""

    ticket_id: str
    subject: str
    body: str
    customer_tier: str

    category: str | None
    confidence: float | None

    reply_draft: str | None

    route_history: Annotated[list[str], append_history]

    # Final routing decision made by ``routing_decision`` (may differ from ``category``).
    route: str | None


def create_initial_state(
    *, ticket_id: str, subject: str, body: str, customer_tier: str
) -> TicketState:
    return TicketState(
        ticket_id=ticket_id,
        subject=subject,
        body=body,
        customer_tier=customer_tier,
        category=None,
        confidence=None,
        reply_draft=None,
        route_history=[RECEIVED],
        route=None,
    )
