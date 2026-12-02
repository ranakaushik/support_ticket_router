from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.models.classification import Classification
from app.services.ticket_router import TicketRouterService
from tests.conftest import WorkflowFactory

BILLING_TICKET = {
    "id": "T-123",
    "subject": "Double charged for my subscription",
    "body": "I was charged twice this month.",
    "customer_tier": "premium",
}


def _client(service: TicketRouterService) -> TestClient:
    return TestClient(create_app(settings=Settings(), ticket_router=service))


@pytest.fixture
def client(make_workflow: WorkflowFactory) -> Iterator[TestClient]:
    workflow = make_workflow(Classification(category="billing", confidence=0.92))
    with _client(TicketRouterService(workflow)) as test_client:
        yield test_client


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_post_ticket_returns_triage_result(client: TestClient) -> None:
    response = client.post("/tickets", json=BILLING_TICKET)

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"route", "reply_draft", "confidence", "route_history"}
    assert body["route"] == "billing"
    assert body["confidence"] == 0.92
    assert body["reply_draft"]
    assert body["route_history"] == ["received", "classified:billing", "billing_reply_generated"]


def test_post_ticket_escalation_via_api(make_workflow: WorkflowFactory) -> None:
    workflow = make_workflow(Classification(category="billing", confidence=1.0))
    with _client(TicketRouterService(workflow)) as client:
        response = client.post(
            "/tickets", json={**BILLING_TICKET, "body": "My attorney will call you."}
        )
    body = response.json()
    assert body["route"] == "needs_human"
    assert "keyword_guard_triggered" in body["route_history"]
    assert "premium customer" in body["reply_draft"]


@pytest.mark.parametrize(
    "payload",
    [
        {k: v for k, v in BILLING_TICKET.items() if k != "body"},
        {**BILLING_TICKET, "subject": ""},
        {**BILLING_TICKET, "body": "   "},
        {**BILLING_TICKET, "id": "x" * 65},
    ],
)
def test_post_ticket_validation_errors(client: TestClient, payload: dict[str, str]) -> None:
    assert client.post("/tickets", json=payload).status_code == 422


def test_post_ticket_internal_error_returns_500() -> None:
    class BrokenService(TicketRouterService):
        def __init__(self) -> None:
            pass

        async def route_ticket(self, ticket):  # type: ignore[no-untyped-def]
            raise RuntimeError("graph exploded")

    with _client(BrokenService()) as client:
        response = client.post("/tickets", json=BILLING_TICKET)
    assert response.status_code == 500
    assert response.json() == {"detail": "Failed to process ticket"}


def test_request_id_is_propagated(client: TestClient) -> None:
    response = client.get("/health", headers={"X-Request-ID": "abc-123"})
    assert response.headers["X-Request-ID"] == "abc-123"
