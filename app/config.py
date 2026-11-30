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

    # Default policy template & resilience mode ("closed" or "open")
    default_template_id: str = "default-strict"
    default_fail_mode: str = "closed"
    detector_timeout_ms: float = 250.0

    # Upstream LLM backend ("router", "mock", or "openai")
    upstream_provider: str = "router"
    upstream_base_url: str = "https://api.openai.com/v1"
    upstream_api_key: str = ""
    upstream_timeout_seconds: float = 30.0
    upstream_mock_latency_ms: float = 0.0

    # Multi-cloud / multi-model routing & circuit breaker settings
    multi_cloud_failover_enabled: bool = True
    default_failover_chain: str = "gcp-vertex,aws-bedrock,azure-openai"
    circuit_breaker_failure_threshold: int = 3
    circuit_breaker_recovery_seconds: float = 30.0
    provider_timeout_seconds: float = 10.0

    # Optional real provider endpoints (leave blank for deterministic local simulation)
    gcp_vertex_endpoint: str = ""
    gcp_vertex_api_key: str = ""
    aws_bedrock_endpoint: str = ""
    aws_bedrock_api_key: str = ""
    azure_openai_endpoint: str = ""
    azure_openai_api_key: str = ""

    # Streaming SSE guardrail sliding-window parameters
    stream_holdback_chars: int = 48
    stream_overlap_chars: int = 128

    # Payload guardrails
    max_input_chars: int = 32_000


def get_settings() -> Settings:
    return Settings()
