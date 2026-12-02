"""Service-layer exceptions."""


class TicketRouterError(Exception):
    """Base class for all application errors."""


class ClassificationError(TicketRouterError):
    """Raised when the classifier output cannot be parsed or validated."""


class ReplyGenerationError(TicketRouterError):
    """Raised when a reply draft cannot be generated."""
