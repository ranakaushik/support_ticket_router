"""In-memory record of routed tickets, used by the dashboard.

Counters cover every ticket since process start; only the most recent
``max_records`` tickets are kept in full. State is per process: it resets on
restart and is not shared between uvicorn workers or replicas.
"""

import threading
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import UTC, datetime

from app.graph.state import (
    CLASSIFICATION_FAILED,
    INVALID_CLASSIFICATION,
    KEYWORD_GUARD_TRIGGERED,
    LOW_CONFIDENCE,
)
from app.models.classification import NEEDS_HUMAN, VALID_CATEGORIES
from app.models.dashboard import DashboardStats, TicketRecordOut

ESCALATION_REASONS: tuple[str, ...] = (
    "keyword_guard",
    "low_confidence",
    "classification_failed",
    "invalid_classification",
    "model_needs_human",
)

_HISTORY_TO_REASON: tuple[tuple[str, str], ...] = (
    (KEYWORD_GUARD_TRIGGERED, "keyword_guard"),
    (CLASSIFICATION_FAILED, "classification_failed"),
    (INVALID_CLASSIFICATION, "invalid_classification"),
    (LOW_CONFIDENCE, "low_confidence"),
)


def escalation_reason(route: str, route_history: list[str]) -> str | None:
    """Explain why a ticket went to a human, from its route history."""
    if route != NEEDS_HUMAN:
        return None
    for event, reason in _HISTORY_TO_REASON:
        if event in route_history:
            return reason
    return "model_needs_human"


@dataclass(frozen=True, slots=True)
class TicketRecord:
    ticket_id: str
    subject: str
    customer_tier: str
    route: str
    confidence: float
    route_history: list[str]
    reply_draft: str
    duration_ms: float
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))


class TicketHistoryStore:
    def __init__(self, max_records: int = 200) -> None:
        self._lock = threading.Lock()
        self._recent: deque[TicketRecord] = deque(maxlen=max_records)
        self._started_at = datetime.now(UTC)
        self._total = 0
        self._confidence_sum = 0.0
        self._duration_sum = 0.0
        self._by_route: Counter[str] = Counter()
        self._by_tier: Counter[str] = Counter()
        self._reasons: Counter[str] = Counter()

    def add(self, record: TicketRecord) -> None:
        reason = escalation_reason(record.route, record.route_history)
        with self._lock:
            self._recent.append(record)
            self._total += 1
            self._confidence_sum += record.confidence
            self._duration_sum += record.duration_ms
            self._by_route[record.route] += 1
            self._by_tier[record.customer_tier] += 1
            if reason:
                self._reasons[reason] += 1

    def stats(self, recent_limit: int = 50) -> DashboardStats:
        with self._lock:
            total = self._total
            escalated = self._by_route[NEEDS_HUMAN]
            recent = list(self._recent)[-recent_limit:][::-1]
            return DashboardStats(
                started_at=self._started_at,
                total=total,
                escalated=escalated,
                escalation_rate=escalated / total if total else 0.0,
                avg_confidence=self._confidence_sum / total if total else None,
                avg_duration_ms=self._duration_sum / total if total else None,
                by_route={c: self._by_route[c] for c in sorted(VALID_CATEGORIES)},
                by_tier=dict(self._by_tier.most_common()),
                escalation_reasons={r: self._reasons[r] for r in ESCALATION_REASONS},
                recent=[
                    TicketRecordOut(
                        ticket_id=r.ticket_id,
                        subject=r.subject,
                        customer_tier=r.customer_tier,
                        route=r.route,
                        confidence=r.confidence,
                        escalation_reason=escalation_reason(r.route, r.route_history),
                        route_history=r.route_history,
                        reply_draft=r.reply_draft,
                        duration_ms=r.duration_ms,
                        created_at=r.created_at,
                    )
                    for r in recent
                ],
            )
