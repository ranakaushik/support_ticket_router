import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.models.classification import Classification
from app.services.ticket_history import TicketHistoryStore, TicketRecord, escalation_reason
from app.services.ticket_router import TicketRouterService
from tests.conftest import WorkflowFactory


def _ticket(ticket_id: str, body: str, tier: str = "premium") -> dict[str, str]:
    return {"id": ticket_id, "subject": "Help", "body": body, "customer_tier": tier}


@pytest.mark.parametrize(
    ("route", "history", "expected"),
    [
        ("billing", ["received", "classified:billing", "billing_reply_generated"], None),
        ("needs_human", ["received", "keyword_guard_triggered"], "keyword_guard"),
        ("needs_human", ["received", "low_confidence_escalation"], "low_confidence"),
        ("needs_human", ["received", "classification_failed"], "classification_failed"),
        ("needs_human", ["received", "invalid_classification"], "invalid_classification"),
        ("needs_human", ["received", "classified:needs_human"], "model_needs_human"),
    ],
)
def test_escalation_reason(route: str, history: list[str], expected: str | None) -> None:
    assert escalation_reason(route, history) == expected


def test_store_counts_all_but_keeps_only_recent() -> None:
    store = TicketHistoryStore(max_records=2)
    for i in range(3):
        store.add(TicketRecord(f"T-{i}", "s", "free", "billing", 0.9, [], "r", 10.0))
    stats = store.stats()
    assert stats.total == 3
    assert [r.ticket_id for r in stats.recent] == ["T-2", "T-1"]  # newest first, bounded
    assert stats.by_route["billing"] == 3
    assert stats.avg_confidence == pytest.approx(0.9)


def test_empty_stats() -> None:
    stats = TicketHistoryStore().stats()
    assert stats.total == 0
    assert stats.escalation_rate == 0.0
    assert stats.avg_confidence is None
    assert set(stats.by_route) == {"billing", "technical", "account", "needs_human"}


def test_stats_endpoint_reflects_routed_tickets(make_workflow: WorkflowFactory) -> None:
    workflow = make_workflow(Classification(category="billing", confidence=0.9))
    app = create_app(settings=Settings(), ticket_router=TicketRouterService(workflow))
    with TestClient(app) as client:
        client.post("/tickets", json=_ticket("T-1", "Charged twice"))
        client.post("/tickets", json=_ticket("T-2", "My lawyer will call", tier="free"))
        stats = client.get("/api/stats").json()

    assert stats["total"] == 2
    assert stats["escalated"] == 1
    assert stats["escalation_rate"] == 0.5
    assert stats["by_route"]["billing"] == 1
    assert stats["by_route"]["needs_human"] == 1
    assert stats["escalation_reasons"]["keyword_guard"] == 1
    assert stats["by_tier"] == {"premium": 1, "free": 1}
    assert [r["ticket_id"] for r in stats["recent"]] == ["T-2", "T-1"]
    assert stats["recent"][0]["escalation_reason"] == "keyword_guard"


def test_dashboard_page_is_served(make_workflow: WorkflowFactory) -> None:
    workflow = make_workflow(Classification(category="billing", confidence=0.9))
    app = create_app(settings=Settings(), ticket_router=TicketRouterService(workflow))
    with TestClient(app) as client:
        response = client.get("/dashboard")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "/api/stats" in response.text
