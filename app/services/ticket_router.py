"""Application service that runs a ticket through the triage graph."""

import logging
import time
from typing import Any, cast

from langgraph.graph.state import CompiledStateGraph

from app.graph.state import TicketState, create_initial_state
from app.models.classification import NEEDS_HUMAN
from app.models.ticket import TicketRequest, TicketResponse
from app.services.ticket_history import TicketHistoryStore, TicketRecord

logger = logging.getLogger(__name__)


class TicketRouterService:
    """Thin façade over the compiled LangGraph workflow."""

    def __init__(
        self,
        workflow: CompiledStateGraph[Any, Any, Any, Any],
        history: TicketHistoryStore | None = None,
    ) -> None:
        self._workflow = workflow
        self._history = history or TicketHistoryStore()

    @property
    def history(self) -> TicketHistoryStore:
        return self._history

    async def route_ticket(self, ticket: TicketRequest) -> TicketResponse:
        started = time.perf_counter()
        initial_state = create_initial_state(
            ticket_id=ticket.id,
            subject=ticket.subject,
            body=ticket.body,
            customer_tier=ticket.customer_tier,
        )
        final_state = cast(TicketState, await self._workflow.ainvoke(initial_state))

        response = TicketResponse(
            route=final_state.get("route") or NEEDS_HUMAN,
            reply_draft=final_state.get("reply_draft") or "",
            confidence=final_state.get("confidence") or 0.0,
            route_history=final_state["route_history"],
        )
        duration_ms = round((time.perf_counter() - started) * 1000, 1)
        self._history.add(
            TicketRecord(
                ticket_id=ticket.id,
                subject=ticket.subject,
                customer_tier=ticket.customer_tier,
                route=response.route,
                confidence=response.confidence,
                route_history=response.route_history,
                reply_draft=response.reply_draft,
                duration_ms=duration_ms,
            )
        )
        logger.info(
            "ticket_routed",
            extra={
                "ticket_id": ticket.id,
                "customer_tier": ticket.customer_tier,
                "route": response.route,
                "confidence": response.confidence,
                "route_history": response.route_history,
                "duration_ms": duration_ms,
            },
        )
        return response
