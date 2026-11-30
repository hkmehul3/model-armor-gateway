"""Runtime configuration for the Model Armor LLM Security Gateway."""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Gateway settings configurable via environment variables (prefix: ARMOR_)."""

    model_config = SettingsConfigDict(
        env_prefix="ARMOR_",
        env_file=".env",
        extra="ignore",
    )

    app_name: str = "Model Armor LLM Security Gateway"
    environment: str = "development"
    log_level: str = "INFO"

    # Redis settings
    redis_url: str = "redis://127.0.0.1:6379/0"
    redis_fallback_to_memory: bool = True
    cache_enabled: bool = True
    cache_ttl_seconds: int = 300
    audit_stream_maxlen: int = 10_000

    # Rate limiting & adversarial abuse lockout
    rate_limit_enabled: bool = True
    rate_limit_requests_per_window: int = 120
    rate_limit_window_seconds: int = 60
    strike_lockout_enabled: bool = True
    strike_threshold: int = 5
    strike_window_seconds: int = 300
    strike_lockout_seconds: int = 120

    # Default policy template
    default_template_id: str = "default-strict"

    # Upstream LLM backend ("mock" or "openai")
    upstream_provider: str = "mock"
    upstream_base_url: str = "https://api.openai.com/v1"
    upstream_api_key: str = ""
    upstream_timeout_seconds: float = 30.0
    upstream_mock_latency_ms: float = 0.0

    # Payload guardrails
    max_input_chars: int = 32_000


def get_settings() -> Settings:
    return Settings()
