from collections.abc import Callable

import pytest

from app.config import DEFAULT_ESCALATION_KEYWORDS
from app.graph.nodes import TicketNodes
from app.graph.state import TicketState, create_initial_state
from app.graph.workflow import TicketWorkflow, build_workflow
from app.models.classification import Classification
from app.services.classifier import TicketClassifier
from app.services.keyword_guard import KeywordGuard
from app.services.reply_generator import ReplyGenerator
from tests.fakes import FakeClassifier, FakeReplyGenerator

WorkflowFactory = Callable[..., TicketWorkflow]


@pytest.fixture
def keyword_guard() -> KeywordGuard:
    return KeywordGuard(DEFAULT_ESCALATION_KEYWORDS)


@pytest.fixture
def make_workflow(keyword_guard: KeywordGuard) -> WorkflowFactory:
    def _make(
        classifier: TicketClassifier | Classification | BaseException,
        reply_generator: ReplyGenerator | None = None,
        threshold: float = 0.7,
    ) -> TicketWorkflow:
        if isinstance(classifier, Classification | BaseException):
            classifier = FakeClassifier(classifier)
        nodes = TicketNodes(
            classifier=classifier,
            reply_generator=reply_generator or FakeReplyGenerator(),
            keyword_guard=keyword_guard,
            confidence_threshold=threshold,
        )
        return build_workflow(nodes)

    return _make


def make_state(
    subject: str = "Question",
    body: str = "Hello",
    *,
    ticket_id: str = "T-1",
    customer_tier: str = "free",
) -> TicketState:
    return create_initial_state(
        ticket_id=ticket_id, subject=subject, body=body, customer_tier=customer_tier
    )
