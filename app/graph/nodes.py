"""Graph node implementations. Dependencies are injected via ``TicketNodes``."""

import logging
from typing import Any

from app.graph.routing import decide_route
from app.graph.state import (
    CLASSIFICATION_FAILED,
    ESCALATED_TO_HUMAN,
    TicketState,
    classified,
    reply_fallback,
    reply_generated,
)
from app.models.classification import NEEDS_HUMAN, ReplyCategory
from app.models.ticket import TicketContext
from app.prompts.templates import render_escalation_reply, render_fallback_reply
from app.services.classifier import TicketClassifier
from app.services.keyword_guard import KeywordGuard
from app.services.reply_generator import ReplyGenerator

logger = logging.getLogger(__name__)

NodeUpdate = dict[str, Any]


def _context(state: TicketState) -> TicketContext:
    return TicketContext(
        ticket_id=state["ticket_id"],
        subject=state["subject"],
        body=state["body"],
        customer_tier=state["customer_tier"],
    )


class TicketNodes:
    """Holds node callables bound to their collaborators (constructor injection)."""

    def __init__(
        self,
        *,
        classifier: TicketClassifier,
        reply_generator: ReplyGenerator,
        keyword_guard: KeywordGuard,
        confidence_threshold: float,
    ) -> None:
        self._classifier = classifier
        self._reply_generator = reply_generator
        self._keyword_guard = keyword_guard
        self._confidence_threshold = confidence_threshold

    async def classify_node(self, state: TicketState) -> NodeUpdate:
        """Classify subject + body. Never raises: failures become ``needs_human``."""
        try:
            result = await self._classifier.classify(state["subject"], state["body"])
        except Exception as exc:  # noqa: BLE001 - Rule 2: any classifier failure escalates
            logger.warning(
                "classification_failed",
                extra={"ticket_id": state["ticket_id"], "error": repr(exc)},
            )
            return {
                "category": NEEDS_HUMAN,
                "confidence": 0.0,
                "route_history": [CLASSIFICATION_FAILED, classified(NEEDS_HUMAN)],
            }
        return {
            "category": result.category,
            "confidence": result.confidence,
            "route_history": [classified(result.category)],
        }

    def routing_decision_node(self, state: TicketState) -> NodeUpdate:
        decision = decide_route(state, self._keyword_guard, self._confidence_threshold)
        logger.info(
            "routing_decision",
            extra={
                "ticket_id": state["ticket_id"],
                "category": state.get("category"),
                "confidence": state.get("confidence"),
                "route": decision.route,
                "reason": decision.reason,
            },
        )
        return {"route": decision.route, "route_history": list(decision.history)}

    async def billing_node(self, state: TicketState) -> NodeUpdate:
        return await self._draft_reply(state, "billing")

    async def technical_node(self, state: TicketState) -> NodeUpdate:
        return await self._draft_reply(state, "technical")

    async def account_node(self, state: TicketState) -> NodeUpdate:
        return await self._draft_reply(state, "account")

    def escalate_node(self, state: TicketState) -> NodeUpdate:
        return {
            "reply_draft": render_escalation_reply(state["ticket_id"], state["customer_tier"]),
            "route_history": [ESCALATED_TO_HUMAN],
        }

    async def _draft_reply(self, state: TicketState, category: ReplyCategory) -> NodeUpdate:
        try:
            reply = await self._reply_generator.generate(category, _context(state))
        except Exception as exc:  # noqa: BLE001 - degrade to a safe templated reply
            logger.warning(
                "reply_generation_failed",
                extra={"ticket_id": state["ticket_id"], "category": category, "error": repr(exc)},
            )
            return {
                "reply_draft": render_fallback_reply(
                    state["ticket_id"], state["customer_tier"], category
                ),
                "route_history": [reply_fallback(category)],
            }
        return {"reply_draft": reply, "route_history": [reply_generated(category)]}
