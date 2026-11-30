"""Tests for GuardrailStore (works with both live Redis and in-memory fallback)."""

from __future__ import annotations

import os
from datetime import datetime, timezone

import pytest

from app.config import Settings
from app.schemas import AuditEntry, ConfidenceLevel, PIIAction, PolicyTemplate
from app.storage.redis_store import GuardrailStore


async def _make_store() -> GuardrailStore:
    redis_url = os.getenv("ARMOR_TEST_REDIS_URL", "redis://127.0.0.1:6399/15")
    settings = Settings(
        redis_url=redis_url,
        redis_fallback_to_memory=True,
        rate_limit_requests_per_window=2,
        rate_limit_window_seconds=60,
        strike_threshold=2,
        strike_window_seconds=60,
        strike_lockout_seconds=30,
    )
    store = GuardrailStore(settings)
    await store.connect()
    return store


@pytest.mark.asyncio
async def test_decision_cache_roundtrip() -> None:
    store = await _make_store()
    try:
        key = "armor:cache:test:unit-key"
        assert await store.get_cached_decision(key) is None
        await store.set_cached_decision(key, {"decision": "ALLOW", "score": 0.0})
        cached = await store.get_cached_decision(key)
        assert cached == {"decision": "ALLOW", "score": 0.0}
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_sliding_window_rate_limit_enforced() -> None:
    store = await _make_store()
    tenant = "rl-unit-tenant"
    try:
        await store.clear_tenant_limits(tenant)
        r1 = await store.check_rate_limit(tenant)
        r2 = await store.check_rate_limit(tenant)
        r3 = await store.check_rate_limit(tenant)
        assert r1.allowed is True
        assert r2.allowed is True
        assert r3.allowed is False
        assert r3.retry_after_seconds >= 1
    finally:
        await store.clear_tenant_limits(tenant)
        await store.close()


@pytest.mark.asyncio
async def test_adversarial_strike_lockout() -> None:
    store = await _make_store()
    tenant = "strike-unit-tenant"
    try:
        await store.clear_tenant_limits(tenant)
        assert await store.is_tenant_locked_out(tenant) == 0
        s1, locked1 = await store.record_adversarial_strike(tenant)
        assert s1 == 1 and locked1 is False
        s2, locked2 = await store.record_adversarial_strike(tenant)
        assert s2 == 2 and locked2 is True
        assert await store.is_tenant_locked_out(tenant) > 0
    finally:
        await store.clear_tenant_limits(tenant)
        await store.close()


@pytest.mark.asyncio
async def test_template_upsert_bumps_version_and_audit_records() -> None:
    store = await _make_store()
    try:
        tpl = PolicyTemplate(
            template_id="custom-test-tpl",
            description="Custom unit test template",
            injection_confidence_threshold=ConfidenceLevel.HIGH,
            pii_input_action=PIIAction.BLOCK,
        )
        saved1 = await store.upsert_template(tpl)
        saved2 = await store.upsert_template(tpl)
        assert saved2.version == saved1.version + 1

        entry = AuditEntry(
            event_id="evt123",
            timestamp=datetime.now(timezone.utc).isoformat(),
            tenant_id="tenant-a",
            direction="input",
            decision="BLOCK",
            template_id="default-strict",
            risk_score=0.91,
            pii_count=0,
            injection_count=1,
            latency_ms=0.45,
            cache_hit=False,
            block_reason="prompt_injection_detected",
        )
        await store.record_audit_and_metrics(entry)
        metrics = await store.get_metrics()
        assert metrics["requests_total"] >= 1
        assert metrics["decision:block"] >= 1
        recent = await store.get_recent_audit(limit=10)
        assert any(r.event_id == "evt123" for r in recent)
    finally:
        await store.close()
