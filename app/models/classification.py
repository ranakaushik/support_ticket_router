"""Classification domain model and category constants."""

from typing import Final, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field

Category = Literal["billing", "technical", "account", "needs_human"]
ReplyCategory = Literal["billing", "technical", "account"]

VALID_CATEGORIES: Final[frozenset[str]] = frozenset(get_args(Category))
NEEDS_HUMAN: Final = "needs_human"


class Classification(BaseModel):
    """Structured output the LLM classifier must return."""

    model_config = ConfigDict(extra="ignore")

    category: Category = Field(
        description=(
            "billing: payments, invoices, refunds, subscriptions, pricing. "
            "technical: bugs, errors, outages, integrations, performance. "
            "account: login, password reset, profile, security settings, 2FA. "
            "needs_human: anything ambiguous, multi-issue, sensitive, abusive, or out of scope."
        )
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Calibrated probability (0.0-1.0) that the category is correct.",
    )
