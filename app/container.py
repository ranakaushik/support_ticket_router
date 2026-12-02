"""Composition root: wires concrete implementations together from settings."""

from app.config import Settings
from app.graph.nodes import TicketNodes
from app.graph.workflow import build_workflow
from app.services.classifier import ClaudeTicketClassifier, TicketClassifier
from app.services.gemini import (
    GeminiReplyGenerator,
    GeminiRequestOptions,
    GeminiTicketClassifier,
    create_gemini_client,
)
from app.services.keyword_guard import KeywordGuard
from app.services.llm import ClaudeRequestOptions, create_anthropic_client
from app.services.reply_generator import ClaudeReplyGenerator, ReplyGenerator
from app.services.ticket_router import TicketRouterService


def _gemini_services(settings: Settings) -> tuple[TicketClassifier, ReplyGenerator]:
    client = create_gemini_client(settings)
    classify = GeminiRequestOptions(
        model=settings.gemini_model,
        max_output_tokens=settings.classifier_max_tokens,
        thinking_level=settings.gemini_classifier_thinking_level,
    )
    reply = GeminiRequestOptions(
        model=settings.gemini_model,
        max_output_tokens=settings.reply_max_tokens,
        thinking_level=settings.gemini_reply_thinking_level,
    )
    return GeminiTicketClassifier(client, classify), GeminiReplyGenerator(client, reply)


def _claude_services(settings: Settings) -> tuple[TicketClassifier, ReplyGenerator]:
    client = create_anthropic_client(settings)
    classify = ClaudeRequestOptions(
        model=settings.anthropic_model,
        max_tokens=settings.classifier_max_tokens,
        effort=settings.classifier_effort,
        refusal_fallback=settings.anthropic_refusal_fallback,
    )
    reply = ClaudeRequestOptions(
        model=settings.anthropic_model,
        max_tokens=settings.reply_max_tokens,
        effort=settings.reply_effort,
        refusal_fallback=settings.anthropic_refusal_fallback,
    )
    return ClaudeTicketClassifier(client, classify), ClaudeReplyGenerator(client, reply)


def build_ticket_router(settings: Settings) -> TicketRouterService:
    if settings.llm_provider == "gemini":
        classifier, reply_generator = _gemini_services(settings)
    else:
        classifier, reply_generator = _claude_services(settings)

    nodes = TicketNodes(
        classifier=classifier,
        reply_generator=reply_generator,
        keyword_guard=KeywordGuard(settings.escalation_keywords),
        confidence_threshold=settings.confidence_threshold,
    )
    return TicketRouterService(build_workflow(nodes))
