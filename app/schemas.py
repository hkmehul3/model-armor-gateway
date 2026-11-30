"""Pydantic schemas for Model Armor screening, policy templates, multi-cloud routing, and streaming."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class ConfidenceLevel(str, Enum):
    """Threshold levels matching Model Armor's confidence taxonomy."""

    LOW_AND_ABOVE = "LOW_AND_ABOVE"
    MEDIUM_AND_ABOVE = "MEDIUM_AND_ABOVE"
    HIGH = "HIGH"


CONFIDENCE_THRESHOLDS: dict[ConfidenceLevel, float] = {
    ConfidenceLevel.LOW_AND_ABOVE: 0.35,
    ConfidenceLevel.MEDIUM_AND_ABOVE: 0.55,
    ConfidenceLevel.HIGH: 0.78,
}


class FilterMatchState(str, Enum):
    MATCH_FOUND = "MATCH_FOUND"
    NO_MATCH_FOUND = "NO_MATCH_FOUND"


class GuardrailDecision(str, Enum):
    ALLOW = "ALLOW"
    REDACT = "REDACT"
    BLOCK = "BLOCK"


class PIIAction(str, Enum):
    BLOCK = "BLOCK"
    REDACT = "REDACT"
    AUDIT_ONLY = "AUDIT_ONLY"
    DISABLED = "DISABLED"


class FailMode(str, Enum):
    """Behavior when a guardrail dependency errors or exceeds its latency budget."""

    CLOSED = "closed"
    OPEN = "open"


class Direction(str, Enum):
    INPUT = "input"
    OUTPUT = "output"


class InjectionFinding(BaseModel):
    rule_id: str
    category: str
    score: float = Field(ge=0.0, le=1.0)
    confidence: str
    matched_text: str
    obfuscation_layer: str = "raw"
    explanation: str


class PIIFinding(BaseModel):
    entity_type: str
    start: int
    end: int
    redacted_placeholder: str
    masked_preview: str
    confidence: float = Field(ge=0.0, le=1.0)
    validated_checksum: bool = False


class FilterResult(BaseModel):
    match_state: FilterMatchState
    risk_score: float = Field(default=0.0, ge=0.0, le=1.0)
    findings_count: int = 0


class PolicyTemplate(BaseModel):
    """Configurable Model Armor-style screening policy template."""

    template_id: str = Field(min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")
    version: int = 1
    description: str = ""
    injection_enabled: bool = True
    injection_confidence_threshold: ConfidenceLevel = ConfidenceLevel.MEDIUM_AND_ABOVE
    block_on_injection: bool = True
    pii_input_action: PIIAction = PIIAction.REDACT
    pii_output_action: PIIAction = PIIAction.REDACT
    pii_entity_types: list[str] | None = None  # None => all supported types
    output_exfil_block: bool = True
    system_prompt_leak_block: bool = True
    fail_mode: FailMode = FailMode.CLOSED


class ScreeningReport(BaseModel):
    """Full inspection outcome returned for prompt or response screening."""

    decision: GuardrailDecision
    direction: Direction
    template_id: str
    template_version: int
    sanitized_text: str
    was_redacted: bool = False
    cache_hit: bool = False
    degraded: bool = False
    latency_ms: float
    injection_filter: FilterResult
    pii_filter: FilterResult
    injection_findings: list[InjectionFinding] = Field(default_factory=list)
    pii_findings: list[PIIFinding] = Field(default_factory=list)
    deobfuscation_layers: list[str] = Field(default_factory=list)
    block_reason: str | None = None


class SanitizePromptRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=32_000)
    template_id: str | None = None
    context: list[str] = Field(
        default_factory=list,
        description="Optional retrieved RAG documents / tool outputs to screen for indirect injection.",
    )
    bypass_cache: bool = False


class SanitizeResponseRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=32_000)
    template_id: str | None = None
    system_prompt_fingerprint: str | None = Field(
        default=None,
        description="Optional system prompt snippet to detect verbatim leakage.",
    )
    bypass_cache: bool = False


# --- OpenAI-compatible Multi-Cloud Chat Completions Gateway Schemas ---


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "armor-mock-llm"
    messages: list[ChatMessage] = Field(..., min_length=1)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=1, le=8192)
    stream: bool = False
    provider: str | None = Field(
        default=None,
        description="Optional preferred cloud provider (gcp-vertex, aws-bedrock, azure-openai).",
    )
    fallback_providers: list[str] | None = Field(
        default=None,
        description="Optional ordered failover cloud providers if the primary is unhealthy or trips.",
    )
    template_id: str | None = None
    bypass_cache: bool = False


class ChatChoice(BaseModel):
    index: int = 0
    message: ChatMessage
    finish_reason: str = "stop"


class RoutingMetadata(BaseModel):
    selected_provider: str
    cloud: str
    fallback_used: bool = False
    attempts: list[str] = Field(default_factory=list)
    provider_errors: dict[str, str] = Field(default_factory=dict)


class ArmorGatewayMetadata(BaseModel):
    request_id: str
    template_id: str
    input_report: ScreeningReport
    output_report: ScreeningReport | None = None
    routing: RoutingMetadata | None = None
    total_gateway_overhead_ms: float
    upstream_latency_ms: float


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[ChatChoice]
    armor: ArmorGatewayMetadata


class ProviderCircuitStatus(BaseModel):
    provider: str
    cloud: str
    state: Literal["closed", "open", "half_open"]
    consecutive_failures: int
    failure_threshold: int
    total_requests: int
    total_failures: int
    trips_total: int
    last_error: str | None = None


class ProvidersStatusResponse(BaseModel):
    failover_enabled: bool
    default_chain: list[str]
    providers: list[ProviderCircuitStatus]


class HealthResponse(BaseModel):
    status: str
    redis_connected: bool
    storage_backend: str
    upstream_provider: str
    version: str


class MetricsResponse(BaseModel):
    storage_backend: str
    counters: dict[str, int]
    active_templates: list[str]


class AuditEntry(BaseModel):
    event_id: str
    timestamp: str
    tenant_id: str
    direction: str
    decision: str
    template_id: str
    risk_score: float
    pii_count: int
    injection_count: int
    latency_ms: float
    cache_hit: bool
    block_reason: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)
