"""FastAPI application factory."""

import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response

from app import __version__
from app.api.dashboard import router as dashboard_router
from app.api.routes import router
from app.config import Settings, get_settings
from app.container import build_ticket_router
from app.logging_config import configure_logging
from app.services.ticket_router import TicketRouterService

logger = logging.getLogger(__name__)

REQUEST_ID_HEADER = "X-Request-ID"


def create_app(
    settings: Settings | None = None,
    ticket_router: TicketRouterService | None = None,
) -> FastAPI:
    """Build the app. Pass ``ticket_router`` to inject a pre-built service (e.g. in tests)."""
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.ticket_router = ticket_router or build_ticket_router(settings)
        logger.info(
            "application_started",
            extra={
                "provider": settings.llm_provider,
                "model": settings.active_model,
                "version": __version__,
            },
        )
        yield
        logger.info("application_stopped")

    app = FastAPI(
        title="Support Ticket Router",
        description="LangGraph-based first-stage triage for customer support tickets.",
        version=__version__,
        lifespan=lifespan,
    )
    app.include_router(router)
    app.include_router(dashboard_router)

    @app.middleware("http")
    async def request_logging(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request_id = request.headers.get(REQUEST_ID_HEADER) or uuid.uuid4().hex
        started = time.perf_counter()
        response = await call_next(request)
        response.headers[REQUEST_ID_HEADER] = request_id
        logger.info(
            "http_request",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": round((time.perf_counter() - started) * 1000, 1),
            },
        )
        return response

    return app


app = create_app()
