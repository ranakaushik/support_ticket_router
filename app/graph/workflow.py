"""Graph assembly."""

from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.graph.nodes import TicketNodes
from app.graph.routing import (
    ACCOUNT_NODE,
    BILLING_NODE,
    CLASSIFY_NODE,
    ESCALATE_NODE,
    ROUTING_NODE,
    TECHNICAL_NODE,
    select_next_node,
)
from app.graph.state import TicketState
from app.models.classification import Classification, ReplyCategory
from app.models.ticket import TicketContext
from app.services.keyword_guard import KeywordGuard

TicketWorkflow = CompiledStateGraph[Any, Any, Any, Any]

_REPLY_NODES: tuple[str, ...] = (BILLING_NODE, TECHNICAL_NODE, ACCOUNT_NODE, ESCALATE_NODE)


def build_workflow(nodes: TicketNodes) -> TicketWorkflow:
    """START -> classify_node -> routing_decision -> {billing|technical|account|escalate} -> END."""
    graph = StateGraph(TicketState)

    graph.add_node(CLASSIFY_NODE, nodes.classify_node)
    graph.add_node(ROUTING_NODE, nodes.routing_decision_node)
    graph.add_node(BILLING_NODE, nodes.billing_node)
    graph.add_node(TECHNICAL_NODE, nodes.technical_node)
    graph.add_node(ACCOUNT_NODE, nodes.account_node)
    graph.add_node(ESCALATE_NODE, nodes.escalate_node)

    graph.add_edge(START, CLASSIFY_NODE)
    graph.add_edge(CLASSIFY_NODE, ROUTING_NODE)
    graph.add_conditional_edges(ROUTING_NODE, select_next_node, list(_REPLY_NODES))
    for node in _REPLY_NODES:
        graph.add_edge(node, END)

    return graph.compile()


class _UnusedClassifier:
    async def classify(self, subject: str, body: str) -> Classification:
        raise NotImplementedError


class _UnusedReplyGenerator:
    async def generate(self, category: ReplyCategory, ticket: TicketContext) -> str:
        raise NotImplementedError


def generate_mermaid() -> str:
    """Render the graph topology as Mermaid without needing LLM credentials."""
    nodes = TicketNodes(
        classifier=_UnusedClassifier(),
        reply_generator=_UnusedReplyGenerator(),
        keyword_guard=KeywordGuard([]),
        confidence_threshold=0.7,
    )
    return build_workflow(nodes).get_graph().draw_mermaid().strip()
