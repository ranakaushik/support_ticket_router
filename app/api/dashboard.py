"""Dashboard page and the stats endpoint it polls."""

from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, Query
from fastapi.responses import FileResponse

from app.api.dependencies import get_ticket_history
from app.models.dashboard import DashboardStats
from app.services.ticket_history import TicketHistoryStore

DASHBOARD_HTML = Path(__file__).resolve().parents[1] / "static" / "dashboard.html"

router = APIRouter()


@router.get("/dashboard", include_in_schema=False)
async def dashboard() -> FileResponse:
    return FileResponse(DASHBOARD_HTML, media_type="text/html")


@router.get("/api/stats", response_model=DashboardStats, tags=["dashboard"])
async def stats(
    history: Annotated[TicketHistoryStore, Depends(get_ticket_history)],
    recent: Annotated[int, Query(ge=1, le=200)] = 50,
) -> DashboardStats:
    return history.stats(recent_limit=recent)
