"""Schemas for the triage dashboard."""

from datetime import datetime

from pydantic import BaseModel


class TicketRecordOut(BaseModel):
    ticket_id: str
    subject: str
    customer_tier: str
    route: str
    confidence: float
    escalation_reason: str | None
    route_history: list[str]
    reply_draft: str
    duration_ms: float
    created_at: datetime


class DashboardStats(BaseModel):
    started_at: datetime
    total: int
    escalated: int
    escalation_rate: float
    avg_confidence: float | None
    avg_duration_ms: float | None
    by_route: dict[str, int]
    by_tier: dict[str, int]
    escalation_reasons: dict[str, int]
    recent: list[TicketRecordOut]
