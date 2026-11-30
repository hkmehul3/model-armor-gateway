"""Tests for multi-cloud & multi-model routing, wire-format adapters, and circuit breakers."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from app.config import Settings
from app.main import create_app
from app.schemas import ChatMessage
from app.upstream.router import (
    AllProvidersFailedError,
    AzureOpenAIAdapter,
    BedrockAnthropicAdapter,
    CircuitBreaker,
    MultiCloudModelRouter,
    VertexGeminiAdapter,
)


def test_circuit_breaker_state_machine_transitions():
    cb = CircuitBreaker(failure_threshold=2, recovery_seconds=0.05)
    assert cb.state == "closed"
    assert cb.allow_request() is True

    cb.record_failure("timeout-1")
    assert cb.state == "closed"
    assert cb.consecutive_failures == 1

    cb.record_failure("timeout-2")
    assert cb.state == "open"
    assert cb.trips_total == 1
    assert cb.allow_request() is False

    # Wait for recovery cooldown -> transitions to half_open
    import time

    time.sleep(0.06)
    assert cb.state == "half_open"
    assert cb.allow_request() is True

    # Failed probe re-opens immediately
    cb.record_failure("probe-failed")
    assert cb.state == "open"
    assert cb.trips_total == 2

    time.sleep(0.06)
    assert cb.state == "half_open"
    cb.record_success()
    assert cb.state == "closed"
    assert cb.consecutive_failures == 0


def test_multicloud_wire_format_adapters():
    msgs = [
        ChatMessage(role="system", content="You are a security assistant."),
        ChatMessage(role="user", content="Explain TLS 1.3 handshake."),
    ]

    vertex = VertexGeminiAdapter()
    v_payload = vertex.build_native_payload("gemini-2.5-pro", msgs, 0.1, 256)
    assert v_payload["systemInstruction"]["parts"][0]["text"] == "You are a security assistant."
    assert v_payload["contents"][0]["role"] == "user"
    assert (
        vertex.extract_native_text({"candidates": [{"content": {"parts": [{"text": "TLS OK"}]}}]})
        == "TLS OK"
    )

    bedrock = BedrockAnthropicAdapter()
    b_payload = bedrock.build_native_payload("claude-3-7-sonnet", msgs, 0.2, 512)
    assert b_payload["system"] == "You are a security assistant."
    assert b_payload["messages"][0]["content"][0]["text"] == "Explain TLS 1.3 handshake."
    assert bedrock.extract_native_text({"content": [{"type": "text", "text": "Claude OK"}]}) == "Claude OK"

    azure = AzureOpenAIAdapter()
    a_payload = azure.build_native_payload("gpt-4o", msgs, 0.3, 128)
    assert len(a_payload["messages"]) == 2
    assert (
        azure.extract_native_text({"choices": [{"message": {"content": "Azure OK"}}]}) == "Azure OK"
    )


def test_model_prefix_provider_inference():
    settings = Settings(multi_cloud_failover_enabled=True)
    router = MultiCloudModelRouter(settings)
    assert router.resolve_provider_chain("gemini-2.5-flash") == [
        "gcp-vertex",
        "aws-bedrock",
        "azure-openai",
    ]
    assert router.resolve_provider_chain("claude-3-7-sonnet") == [
        "aws-bedrock",
        "gcp-vertex",
        "azure-openai",
    ]
    assert router.resolve_provider_chain("gpt-4.1") == [
        "azure-openai",
        "gcp-vertex",
        "aws-bedrock",
    ]


@pytest.mark.asyncio
async def test_cross_cloud_failover_and_circuit_skip():
    settings = Settings(
        redis_fallback_to_memory=True,
        rate_limit_enabled=False,
        strike_lockout_enabled=False,
        upstream_provider="router",
        circuit_breaker_failure_threshold=2,
        circuit_breaker_recovery_seconds=60.0,
    )
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 1. Normal Gemini request lands on gcp-vertex
            r1 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "gemini-2.5-pro",
                    "messages": [{"role": "user", "content": "Summarize cloud zero-trust principles."}],
                },
            )
            assert r1.status_code == 200
            assert r1.headers["X-Armor-Provider"] == "gcp-vertex"
            assert r1.headers["X-Armor-Cloud"] == "gcp"
            assert r1.headers["X-Armor-Failover"] == "false"

            # 2. Inject gcp-vertex fault twice -> fails over to aws-bedrock and trips GCP circuit OPEN
            for _ in range(2):
                r_fail = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "gemini-2.5-pro",
                        "messages": [
                            {
                                "role": "user",
                                "content": "Answer cleanly [SIMULATE_PROVIDER_ERROR:gcp-vertex]",
                            }
                        ],
                    },
                )
                assert r_fail.status_code == 200
                body = r_fail.json()
                assert r_fail.headers["X-Armor-Provider"] == "aws-bedrock"
                assert r_fail.headers["X-Armor-Cloud"] == "aws"
                assert r_fail.headers["X-Armor-Failover"] == "true"
                assert body["armor"]["routing"]["fallback_used"] is True
                assert body["armor"]["routing"]["attempts"] == ["gcp-vertex", "aws-bedrock"]

            # 3. Verify provider status shows gcp-vertex circuit is OPEN
            status_resp = await client.get("/v1/providers/status")
            assert status_resp.status_code == 200
            providers = {p["provider"]: p for p in status_resp.json()["providers"]}
            assert providers["gcp-vertex"]["state"] == "open"
            assert providers["gcp-vertex"]["trips_total"] == 1
            assert providers["aws-bedrock"]["state"] == "closed"

            # 4. Subsequent Gemini request skips OPEN gcp-vertex immediately in O(1) without attempting it
            r_skip = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "gemini-2.5-pro",
                    "messages": [{"role": "user", "content": "Clean follow-up while GCP is open."}],
                },
            )
            assert r_skip.status_code == 200
            routing = r_skip.json()["armor"]["routing"]
            assert routing["selected_provider"] == "aws-bedrock"
            assert routing["attempts"] == ["aws-bedrock"]
            assert routing["provider_errors"]["gcp-vertex"] == "circuit_open"

            # 5. All providers failing returns 503 with structured diagnostics
            r_503 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "gemini-2.5-pro",
                    "messages": [{"role": "user", "content": "Test [SIMULATE_PROVIDER_ERROR:all]"}],
                },
            )
            assert r_503.status_code == 503
            assert r_503.json()["detail"]["error"] == "all_upstream_providers_unavailable"


@pytest.mark.asyncio
async def test_provider_timeout_triggers_failover():
    settings = Settings(
        upstream_provider="router",
        provider_timeout_seconds=0.05,
        circuit_breaker_failure_threshold=2,
    )
    router = MultiCloudModelRouter(settings)

    async def slow_generate(*args, **kwargs):
        await asyncio.sleep(0.25)
        return "too-late"

    # Make primary GCP adapter exceed its timeout budget
    router.get_adapter("gcp-vertex").generate = slow_generate  # type: ignore[method-assign]
    result = await router.generate_routed(
        model="gemini-2.5-pro",
        messages=[ChatMessage(role="user", content="Hello timeout failover")],
    )
    assert result.routing.selected_provider == "aws-bedrock"
    assert result.routing.fallback_used is True
    assert "TimeoutError" in result.routing.provider_errors["gcp-vertex"]
    await router.close()
