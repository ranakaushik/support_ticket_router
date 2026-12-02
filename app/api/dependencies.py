"""FastAPI dependency providers."""

from fastapi import Request

from app.services.ticket_history import TicketHistoryStore
from app.services.ticket_router import TicketRouterService


def get_ticket_router(request: Request) -> TicketRouterService:
    service: TicketRouterService = request.app.state.ticket_router
    return service


def get_ticket_history(request: Request) -> TicketHistoryStore:
    return get_ticket_router(request).history
