"""Application configuration loaded from environment variables."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_ESCALATION_KEYWORDS: tuple[str, ...] = (
    "lawyer",
    "chargeback",
    "GDPR request",
    "legal notice",
    "attorney",
    "consumer court",
)

LLMProvider = Literal["gemini", "anthropic"]
ThinkingLevel = Literal["minimal", "low", "medium", "high"]
Effort = Literal["low", "medium", "high", "xhigh", "max"]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


class Settings(BaseSettings):
    """Typed runtime settings. Secrets are never hardcoded; they come from the environment."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    app_name: str = "support-ticket-router"

    # Which model provider powers classification and reply drafting.
    llm_provider: LLMProvider = "gemini"

    # Gemini (Google AI Studio). Free tier available: https://aistudio.google.com/apikey
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_timeout_seconds: float = Field(default=60.0, gt=0)
    gemini_max_retries: int = Field(default=2, ge=0)
    # Thinking depth per call; unset = the model's default.
    gemini_classifier_thinking_level: ThinkingLevel | None = "low"
    gemini_reply_thinking_level: ThinkingLevel | None = None

    # Claude (Anthropic API). If ANTHROPIC_API_KEY is unset, the SDK falls back to
    # ANTHROPIC_AUTH_TOKEN or an `ant auth login` profile on disk.
    anthropic_api_key: SecretStr | None = None
    anthropic_model: str = "claude-opus-5-5"
    anthropic_timeout_seconds: float = Field(default=60.0, gt=0)
    anthropic_max_retries: int = Field(default=2, ge=0)
    # Re-run a safety-declined request on Anthropic's recommended fallback model.
    anthropic_refusal_fallback: bool = True

    classifier_effort: Effort = "low"
    classifier_max_tokens: int = Field(default=4096, ge=256)
    reply_effort: Effort = "medium"
    reply_max_tokens: int = Field(default=8192, ge=512)

    confidence_threshold: float = Field(default=0.7, ge=0.0, le=1.0)
    escalation_keywords: list[str] = Field(
        default_factory=lambda: list(DEFAULT_ESCALATION_KEYWORDS)
    )

    log_level: LogLevel = "INFO"

    @property
    def active_model(self) -> str:
        return self.gemini_model if self.llm_provider == "gemini" else self.anthropic_model

    @field_validator(
        "llm_provider", "gemini_classifier_thinking_level", "gemini_reply_thinking_level",
        mode="before",
    )
    @classmethod
    def _lowercase(cls, value: object) -> object:
        return value.lower() if isinstance(value, str) else value

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalise_log_level(cls, value: object) -> object:
        return value.upper() if isinstance(value, str) else value


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings instance (cached)."""
    return Settings()
