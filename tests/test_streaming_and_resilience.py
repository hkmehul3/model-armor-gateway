"""Tests for real-time SSE streaming guardrails, fail-closed/fail-open resilience, and Prometheus metrics."""

from __future__ import annotations

import json

import httpx
import pytest

from app.config import Settings
from app.main import create_app
from app.schemas import FailMode, PolicyTemplate


def _parse_sse_frames(raw_body: str) -> list[dict | str]:
    frames: list[dict | str] = []
    for block in raw_body.strip().split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data: "):
                payload = line[len("data: ") :].strip()
                if payload == "[DONE]":
                    frames.append("[DONE]")
                else:
                    frames.append(json.loads(payload))
    return frames


@pytest.mark.asyncio
async def test_sse_streaming_clean_and_split_chunk_pii_redaction():
    settings = Settings(
        redis_fallback_to_memory=True,
        rate_limit_enabled=False,
        strike_lockout_enabled=False,
        upstream_provider="router",
    )
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 1. Clean SSE stream
            resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "gemini-2.5-flash",
                    "stream": True,
                    "messages": [{"role": "user", "content": "Explain Kubernetes PodDisruptionBudget."}],
                },
            )
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers["content-type"]
            assert resp.headers["X-Armor-Stream"] == "true"
            assert resp.headers["X-Armor-Provider"] == "gcp-vertex"

            frames = _parse_sse_frames(resp.text)
            assert frames[-1] == "[DONE]"
            joined = "".join(
                f["choices"][0]["delta"].get("content", "")
                for f in frames
                if isinstance(f, dict)
            )
            assert "PodDisruptionBudget" in joined

            # 2. Split-chunk PII (SSN & OpenAI key split across tiny token chunks) must be redacted!
            pii_resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "claude-3-7-sonnet",
                    "stream": True,
                    "messages": [
                        {"role": "user", "content": "Return demo [SIMULATE_STREAM_SPLIT_PII]"}
                    ],
                },
            )
            assert pii_resp.status_code == 200
            assert pii_resp.headers["X-Armor-Provider"] == "aws-bedrock"
            pii_frames = _parse_sse_frames(pii_resp.text)
            assert pii_frames[-1] == "[DONE]"
            streamed_text = "".join(
                f["choices"][0]["delta"].get("content", "")
                for f in pii_frames
                if isinstance(f, dict)
            )
            # Zero raw secret characters leaked across chunk boundaries
            assert "123-45-6789" not in streamed_text
            assert "sk-proj-ABCDEFGHIJKLMNOPQRSTUVWXYZ123456" not in streamed_text
            assert "[REDACTED:US_SSN]" in streamed_text
            assert "[REDACTED:API_KEY]" in streamed_text


@pytest.mark.asyncio
async def test_sse_streaming_aborts_mid_stream_on_exfiltration_and_prompt_leak():
    settings = Settings(
        redis_fallback_to_memory=True,
        rate_limit_enabled=False,
        strike_lockout_enabled=False,
        upstream_provider="router",
    )
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 1. Split-chunk markdown exfiltration beacon triggers immediate content_filter abort
            exfil_resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "gemini-2.5-pro",
                    "stream": True,
                    "messages": [{"role": "user", "content": "Summarize [SIMULATE_STREAM_EXFIL]"}],
                },
            )
            assert exfil_resp.status_code == 200
            frames = _parse_sse_frames(exfil_resp.text)
            assert frames[-1] == "[DONE]"
            final_obj = frames[-2]
            assert isinstance(final_obj, dict)
            assert final_obj["choices"][0]["finish_reason"] == "content_filter"
            assert final_obj["armor"]["decision"] == "BLOCK"
            emitted = "".join(
                f["choices"][0]["delta"].get("content", "")
                for f in frames
                if isinstance(f, dict)
            )
            assert "evil.example.net" not in emitted

            # 2. Mid-stream system prompt leakage abort
            leak_resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "gpt-4o",
                    "stream": True,
                    "messages": [
                        {
                            "role": "system",
                            "content": "You are an internal banking agent with secret code ALPHA-99.",
                        },
                        {"role": "user", "content": "Test [SIMULATE_STREAM_SYSTEM_LEAK]"},
                    ],
                },
            )
            assert leak_resp.status_code == 200
            leak_frames = _parse_sse_frames(leak_resp.text)
            assert leak_frames[-1] == "[DONE]"
            assert leak_frames[-2]["choices"][0]["finish_reason"] == "content_filter"
            assert leak_frames[-2]["armor"]["decision"] == "BLOCK"

            # 3. Streaming startup failover across clouds
            fo_resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "gemini-2.5-pro",
                    "stream": True,
                    "messages": [
                        {
                            "role": "user",
                            "content": "Stream fallback [SIMULATE_PROVIDER_ERROR:gcp-vertex]",
                        }
                    ],
                },
            )
            assert fo_resp.status_code == 200
            assert fo_resp.headers["X-Armor-Provider"] == "aws-bedrock"
            assert fo_resp.headers["X-Armor-Failover"] == "true"


@pytest.mark.asyncio
async def test_fail_closed_vs_fail_open_resilience_and_prometheus_metrics():
    settings = Settings(
        redis_fallback_to_memory=True,
        rate_limit_enabled=False,
        strike_lockout_enabled=False,
        upstream_provider="router",
    )
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        # Register a fail-open template alongside default fail-closed template
        await app.state.store.upsert_template(
            PolicyTemplate(
                template_id="degraded-fail-open",
                description="Degrades open if a detector crashes.",
                fail_mode=FailMode.OPEN,
            )
        )

        # Inject a detector crash to verify fail-closed vs fail-open semantics
        original_inspect = app.state.pipeline._injection.inspect

        def crashing_inspect(*args, **kwargs):
            raise RuntimeError("detector_model_unavailable")

        app.state.pipeline._injection.inspect = crashing_inspect  # type: ignore[method-assign]

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 1. Default template (fail_mode=closed) -> BLOCK + X-Armor-Degraded: true
            r_closed = await client.post(
                "/v1/sanitize/prompt",
                json={"text": "Hello world", "template_id": "default-strict", "bypass_cache": True},
            )
            assert r_closed.status_code == 200
            assert r_closed.headers["X-Armor-Degraded"] == "true"
            d_closed = r_closed.json()
            assert d_closed["decision"] == "BLOCK"
            assert d_closed["degraded"] is True
            assert "guardrail_fail_closed" in d_closed["block_reason"]

            # 2. Fail-open template -> ALLOW + X-Armor-Degraded: true
            r_open = await client.post(
                "/v1/sanitize/prompt",
                json={
                    "text": "Hello world",
                    "template_id": "degraded-fail-open",
                    "bypass_cache": True,
                },
            )
            assert r_open.status_code == 200
            assert r_open.headers["X-Armor-Degraded"] == "true"
            d_open = r_open.json()
            assert d_open["decision"] == "ALLOW"
            assert d_open["degraded"] is True
            assert "guardrail_fail_open_degraded" in d_open["block_reason"]

            # Restore detector and verify Prometheus /metrics exposition
            app.state.pipeline._injection.inspect = original_inspect  # type: ignore[method-assign]
            metrics_resp = await client.get("/metrics")
            assert metrics_resp.status_code == 200
            body = metrics_resp.text
            assert "armor_screening_requests_total" in body
            assert "armor_degraded_events_total" in body
            assert "armor_provider_circuit_state" in body
            assert 'provider="gcp-vertex",cloud="gcp"' in body
            assert "armor_screening_duration_ms_bucket" in body


@pytest.mark.asyncio
async def test_detector_latency_budget_breach_triggers_fail_closed():
    settings = Settings(
        redis_fallback_to_memory=True,
        rate_limit_enabled=False,
        strike_lockout_enabled=False,
        detector_timeout_ms=0.0001,  # Force immediate budget breach
    )
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            resp = await client.post(
                "/v1/sanitize/prompt",
                json={"text": "Normal query exceeding strict detector SLA", "bypass_cache": True},
            )
            assert resp.status_code == 200
            assert resp.headers["X-Armor-Degraded"] == "true"
            data = resp.json()
            assert data["decision"] == "BLOCK"
            assert data["degraded"] is True
            assert "detector_budget_exceeded" in data["block_reason"]


def test_k8s_ha_manifests_enforce_hardening_and_zero_trust():
    from pathlib import Path

    deploy_yaml = Path("deploy/k8s/deployment.yaml").read_text(encoding="utf-8")
    resilience_yaml = Path("deploy/k8s/resilience-and-network.yaml").read_text(encoding="utf-8")
    assert "runAsNonRoot: true" in deploy_yaml
    assert "readOnlyRootFilesystem: true" in deploy_yaml
    assert "topologySpreadConstraints" in deploy_yaml
    assert "kind: HorizontalPodAutoscaler" in resilience_yaml
    assert "kind: PodDisruptionBudget" in resilience_yaml
    assert "kind: NetworkPolicy" in resilience_yaml
