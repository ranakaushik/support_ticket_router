"""HTTP routes."""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.dependencies import get_ticket_router
from app.models.ticket import HealthResponse, TicketRequest, TicketResponse
from app.services.ticket_router import TicketRouterService

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["ops"])
async def health() -> HealthResponse:
    return HealthResponse()


@router.post(
    "/tickets",
    response_model=TicketResponse,
    tags=["tickets"],
    summary="Triage a support ticket",
)
async def create_ticket(
    ticket: TicketRequest,
    service: Annotated[TicketRouterService, Depends(get_ticket_router)],
) -> TicketResponse:
    try:
        return await service.route_ticket(ticket)
    except Exception as exc:
        logger.exception("ticket_processing_failed", extra={"ticket_id": ticket.id})
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to process ticket",
        ) from exc
