"""API request/response schemas and the internal ticket context."""

from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.models.classification import Category


class TicketRequest(BaseModel):
    """Inbound support ticket."""

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="ignore",
        json_schema_extra={
            "examples": [
                {
                    "id": "T-123",
                    "subject": "Double charged for my subscription",
                    "body": "I was charged twice this month.",
                    "customer_tier": "premium",
                }
            ]
        },
    )

    id: str = Field(min_length=1, max_length=64, description="External ticket identifier.")
    subject: str = Field(min_length=1, max_length=500)
    body: str = Field(min_length=1, max_length=20_000)
    customer_tier: str = Field(min_length=1, max_length=32, examples=["free", "premium"])

    @field_validator("customer_tier")
    @classmethod
    def _normalise_tier(cls, value: str) -> str:
        return value.lower()


class TicketResponse(BaseModel):
    """Triage result returned to the caller."""

    route: Category
    reply_draft: str
    confidence: float = Field(ge=0.0, le=1.0)
    route_history: list[str]


class HealthResponse(BaseModel):
    status: str = "healthy"


@dataclass(frozen=True, slots=True)
class TicketContext:
    """The subset of ticket data that reply generators are allowed to see."""

    ticket_id: str
    subject: str
    body: str
    customer_tier: str

    def as_prompt_variables(self) -> dict[str, str]:
        return {
            "ticket_id": self.ticket_id,
            "subject": self.subject,
            "body": self.body,
            "customer_tier": self.customer_tier,
        }
