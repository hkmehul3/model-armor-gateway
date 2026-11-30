"""Async Redis store for decision caching, sliding-window rate limiting,
adversarial strike lockouts, policy templates, and audit telemetry.

Automatically uses real Redis via `redis.asyncio` and can fall back cleanly to an
in-process memory backend when `redis_fallback_to_memory=True` (e.g., offline unit tests).
"""

from __future__ import annotations

import collections
import json
import time
import uuid
from dataclasses import dataclass
from typing import Any

import redis.asyncio as aioredis

from app.config import Settings
from app.schemas import AuditEntry, ConfidenceLevel, PIIAction, PolicyTemplate

DEFAULT_TEMPLATES: dict[str, PolicyTemplate] = {
    "default-strict": PolicyTemplate(
        template_id="default-strict",
        version=1,
        description="Balanced production guardrail: blocks prompt injection (medium+) and redacts PII/secrets on input & output.",
        injection_enabled=True,
        injection_confidence_threshold=ConfidenceLevel.MEDIUM_AND_ABOVE,
        block_on_injection=True,
        pii_input_action=PIIAction.REDACT,
        pii_output_action=PIIAction.REDACT,
        output_exfil_block=True,
        system_prompt_leak_block=True,
    ),
    "strict-block-all": PolicyTemplate(
        template_id="strict-block-all",
        version=1,
        description="Zero-trust policy: blocks low+ injection confidence and hard-blocks any PII or credential exposure.",
        injection_enabled=True,
        injection_confidence_threshold=ConfidenceLevel.LOW_AND_ABOVE,
        block_on_injection=True,
        pii_input_action=PIIAction.BLOCK,
        pii_output_action=PIIAction.BLOCK,
        output_exfil_block=True,
        system_prompt_leak_block=True,
    ),
    "rag-defense": PolicyTemplate(
        template_id="rag-defense",
        version=1,
        description="Hardened for RAG/agent workloads with untrusted retrieved context and strict output exfil blocking.",
        injection_enabled=True,
        injection_confidence_threshold=ConfidenceLevel.LOW_AND_ABOVE,
        block_on_injection=True,
        pii_input_action=PIIAction.REDACT,
        pii_output_action=PIIAction.REDACT,
        output_exfil_block=True,
        system_prompt_leak_block=True,
    ),
    "audit-only": PolicyTemplate(
        template_id="audit-only",
        version=1,
        description="Shadow / observe mode: logs detections to Redis audit stream without blocking or mutating payloads.",
        injection_enabled=True,
        injection_confidence_threshold=ConfidenceLevel.MEDIUM_AND_ABOVE,
        block_on_injection=False,
        pii_input_action=PIIAction.AUDIT_ONLY,
        pii_output_action=PIIAction.AUDIT_ONLY,
        output_exfil_block=False,
        system_prompt_leak_block=False,
    ),
}

# Atomic lockout check + sliding-window rate limiter executed in 1 Redis RTT
_ACCESS_CONTROL_LUA = """
local lockout_key = KEYS[1]
local rl_key = KEYS[2]
local check_lockout = tonumber(ARGV[1])
local check_rl = tonumber(ARGV[2])
local now_ms = tonumber(ARGV[3])
local window_ms = tonumber(ARGV[4])
local limit = tonumber(ARGV[5])
local member = ARGV[6]

if check_lockout == 1 then
    local lttl = redis.call('TTL', lockout_key)
    if lttl and lttl > 0 then
        return {2, 0, lttl}
    end
end

if check_rl == 0 then
    return {1, 0, 0}
end

redis.call('ZREMRANGEBYSCORE', rl_key, '-inf', now_ms - window_ms)
local count = redis.call('ZCARD', rl_key)
if count >= limit then
    local oldest = redis.call('ZRANGE', rl_key, 0, 0, 'WITHSCORES')
    local retry_ms = window_ms
    if oldest[2] then
        retry_ms = math.max(1, window_ms - (now_ms - tonumber(oldest[2])))
    end
    return {0, count, math.ceil(retry_ms / 1000)}
end
redis.call('ZADD', rl_key, now_ms, member)
redis.call('PEXPIRE', rl_key, window_ms)
return {1, count + 1, 0}
"""

# Atomic sliding-window rate limiter executed server-side in Redis in 1 RTT
_SLIDING_WINDOW_LUA = """
local key = KEYS[1]
local now_ms = tonumber(ARGV[1])
local window_ms = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])
local member = ARGV[4]

redis.call('ZREMRANGEBYSCORE', key, '-inf', now_ms - window_ms)
local count = redis.call('ZCARD', key)
if count >= limit then
    local oldest = redis.call('ZRANGE', key, 0, 0, 'WITHSCORES')
    local retry_ms = window_ms
    if oldest[2] then
        retry_ms = math.max(1, window_ms - (now_ms - tonumber(oldest[2])))
    end
    return {0, count, retry_ms}
end
redis.call('ZADD', key, now_ms, member)
redis.call('PEXPIRE', key, window_ms)
return {1, count + 1, 0}
"""

# Atomic strike counter + lockout trigger in Redis in 1 RTT
_STRIKE_LUA = """
local strike_key = KEYS[1]
local lockout_key = KEYS[2]
local window_sec = tonumber(ARGV[1])
local threshold = tonumber(ARGV[2])
local lockout_sec = tonumber(ARGV[3])

local strikes = redis.call('INCR', strike_key)
if strikes == 1 then
    redis.call('EXPIRE', strike_key, window_sec)
end
local locked = 0
if strikes >= threshold then
    redis.call('SETEX', lockout_key, lockout_sec, tostring(strikes))
    locked = 1
end
return {strikes, locked}
"""


@dataclass(slots=True)
class RateLimitResult:
    allowed: bool
    current_count: int
    limit: int
    retry_after_seconds: int = 0


@dataclass(slots=True)
class AccessControlResult:
    locked_out: bool
    rate_limited: bool
    current_count: int
    limit: int
    retry_after_seconds: int = 0


class GuardrailStore:
    """Unified Redis / In-Memory persistence layer for the gateway."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._redis: aioredis.Redis | None = None
        self._access_control_script: Any = None
        self._rate_limit_script: Any = None
        self._strike_script: Any = None
        self._using_redis: bool = False

        # Short-lived in-process template cache to avoid an extra Redis RTT per request
        self._tpl_local_cache: dict[str, tuple[float, PolicyTemplate]] = {}
        self._tpl_local_ttl_sec: float = 5.0

        # In-memory fallback state
        self._mem_cache: dict[str, tuple[float, str]] = {}
        self._mem_rate: dict[str, collections.deque[float]] = collections.defaultdict(collections.deque)
        self._mem_strikes: dict[str, tuple[float, int]] = {}
        self._mem_lockouts: dict[str, float] = {}
        self._mem_templates: dict[str, PolicyTemplate] = dict(DEFAULT_TEMPLATES)
        self._mem_counters: dict[str, int] = collections.defaultdict(int)
        self._mem_audit: collections.deque[AuditEntry] = collections.deque(maxlen=settings.audit_stream_maxlen)

    @property
    def is_redis_connected(self) -> bool:
        return self._using_redis

    @property
    def backend_name(self) -> str:
        return "redis" if self._using_redis else "memory-fallback"

    async def connect(self) -> None:
        """Connect to Redis and seed default templates; fall back to memory if configured."""
        try:
            client = aioredis.from_url(
                self._settings.redis_url,
                encoding="utf-8",
                decode_responses=True,
                socket_connect_timeout=1.5,
                socket_timeout=1.5,
                max_connections=64,
            )
            await client.ping()
            self._redis = client
            self._access_control_script = client.register_script(_ACCESS_CONTROL_LUA)
            self._rate_limit_script = client.register_script(_SLIDING_WINDOW_LUA)
            self._strike_script = client.register_script(_STRIKE_LUA)
            self._using_redis = True
            await self._seed_default_templates_redis()
        except Exception:
            if not self._settings.redis_fallback_to_memory:
                raise
            self._redis = None
            self._using_redis = False

    async def close(self) -> None:
        if self._redis is not None:
            await self._redis.aclose()
            self._redis = None
            self._using_redis = False

    async def _seed_default_templates_redis(self) -> None:
        assert self._redis is not None
        pipe = self._redis.pipeline()
        for tid, tpl in DEFAULT_TEMPLATES.items():
            pipe.hsetnx("armor:templates", tid, tpl.model_dump_json())
        await pipe.execute()

    # --- Decision Cache ---

    async def get_cached_decision(self, cache_key: str) -> dict[str, Any] | None:
        if not self._settings.cache_enabled:
            return None
        if self._using_redis and self._redis is not None:
            raw = await self._redis.get(cache_key)
            if raw is None:
                return None
            return json.loads(raw)

        entry = self._mem_cache.get(cache_key)
        if entry is None:
            return None
        expires_at, raw = entry
        if time.monotonic() > expires_at:
            self._mem_cache.pop(cache_key, None)
            return None
        return json.loads(raw)

    async def set_cached_decision(self, cache_key: str, payload: dict[str, Any]) -> None:
        if not self._settings.cache_enabled:
            return
        serialized = json.dumps(payload, separators=(",", ":"))
        ttl = self._settings.cache_ttl_seconds
        if self._using_redis and self._redis is not None:
            await self._redis.setex(cache_key, ttl, serialized)
            return

        # Bound memory cache size to avoid unbounded growth in fallback mode
        if len(self._mem_cache) > 5000:
            self._mem_cache.clear()
        self._mem_cache[cache_key] = (time.monotonic() + ttl, serialized)

    # --- Sliding-Window Rate Limiting ---

    async def check_rate_limit(self, tenant_id: str) -> RateLimitResult:
        limit = self._settings.rate_limit_requests_per_window
        window_sec = self._settings.rate_limit_window_seconds
        if not self._settings.rate_limit_enabled:
            return RateLimitResult(allowed=True, current_count=0, limit=limit)

        if self._using_redis and self._rate_limit_script is not None:
            now_ms = int(time.time() * 1000)
            window_ms = window_sec * 1000
            member = f"{now_ms}:{uuid.uuid4().hex[:8]}"
            allowed, count, retry_ms = await self._rate_limit_script(
                keys=[f"armor:ratelimit:{tenant_id}"],
                args=[now_ms, window_ms, limit, member],
            )
            retry_sec = int((int(retry_ms) + 999) // 1000) if int(allowed) == 0 else 0
            return RateLimitResult(
                allowed=bool(int(allowed)),
                current_count=int(count),
                limit=limit,
                retry_after_seconds=retry_sec,
            )

        now = time.monotonic()
        dq = self._mem_rate[tenant_id]
        cutoff = now - window_sec
        while dq and dq[0] <= cutoff:
            dq.popleft()
        if len(dq) >= limit:
            retry = max(1, int(window_sec - (now - dq[0]) + 1))
            return RateLimitResult(
                allowed=False,
                current_count=len(dq),
                limit=limit,
                retry_after_seconds=retry,
            )
        dq.append(now)
        return RateLimitResult(allowed=True, current_count=len(dq), limit=limit)

    # --- Adversarial Strike Lockout ---

    async def is_tenant_locked_out(self, tenant_id: str) -> int:
        """Return remaining lockout seconds (0 if not locked out)."""
        if not self._settings.strike_lockout_enabled:
            return 0
        if self._using_redis and self._redis is not None:
            ttl = await self._redis.ttl(f"armor:lockout:{tenant_id}")
            return max(0, int(ttl)) if ttl and ttl > 0 else 0

        until = self._mem_lockouts.get(tenant_id, 0.0)
        rem = until - time.monotonic()
        if rem <= 0:
            self._mem_lockouts.pop(tenant_id, None)
            return 0
        return int(rem + 1)

    async def record_adversarial_strike(self, tenant_id: str) -> tuple[int, bool]:
        """Increment adversarial strike counter; returns (strikes, newly_locked)."""
        if not self._settings.strike_lockout_enabled:
            return 0, False
        if self._using_redis and self._strike_script is not None:
            strikes, locked = await self._strike_script(
                keys=[f"armor:strikes:{tenant_id}", f"armor:lockout:{tenant_id}"],
                args=[
                    self._settings.strike_window_seconds,
                    self._settings.strike_threshold,
                    self._settings.strike_lockout_seconds,
                ],
            )
            return int(strikes), bool(int(locked))

        now = time.monotonic()
        entry = self._mem_strikes.get(tenant_id)
        if entry is None or now > entry[0]:
            strikes = 1
            expires = now + self._settings.strike_window_seconds
        else:
            expires, prev = entry
            strikes = prev + 1
        self._mem_strikes[tenant_id] = (expires, strikes)
        locked = strikes >= self._settings.strike_threshold
        if locked:
            self._mem_lockouts[tenant_id] = now + self._settings.strike_lockout_seconds
        return strikes, locked

    async def clear_tenant_limits(self, tenant_id: str) -> None:
        """Reset rate limits & lockout state for a tenant (useful for admin/testing)."""
        if self._using_redis and self._redis is not None:
            await self._redis.delete(
                f"armor:ratelimit:{tenant_id}",
                f"armor:strikes:{tenant_id}",
                f"armor:lockout:{tenant_id}",
            )
            return
        self._mem_rate.pop(tenant_id, None)
        self._mem_strikes.pop(tenant_id, None)
        self._mem_lockouts.pop(tenant_id, None)

    # --- Combined Access Control (1 Redis RTT: lockout + sliding-window rate limit) ---

    async def check_access_controls(self, tenant_id: str) -> AccessControlResult:
        limit = self._settings.rate_limit_requests_per_window
        window_sec = self._settings.rate_limit_window_seconds
        check_lockout = self._settings.strike_lockout_enabled
        check_rl = self._settings.rate_limit_enabled

        if not check_lockout and not check_rl:
            return AccessControlResult(
                locked_out=False, rate_limited=False, current_count=0, limit=limit
            )

        if self._using_redis and self._access_control_script is not None:
            now_ms = int(time.time() * 1000)
            window_ms = window_sec * 1000
            member = f"{now_ms}:{uuid.uuid4().hex[:8]}"
            code, count, retry_sec = await self._access_control_script(
                keys=[f"armor:lockout:{tenant_id}", f"armor:ratelimit:{tenant_id}"],
                args=[
                    1 if check_lockout else 0,
                    1 if check_rl else 0,
                    now_ms,
                    window_ms,
                    limit,
                    member,
                ],
            )
            code_int = int(code)
            if code_int == 2:
                return AccessControlResult(
                    locked_out=True,
                    rate_limited=False,
                    current_count=0,
                    limit=limit,
                    retry_after_seconds=int(retry_sec),
                )
            if code_int == 0:
                return AccessControlResult(
                    locked_out=False,
                    rate_limited=True,
                    current_count=int(count),
                    limit=limit,
                    retry_after_seconds=int(retry_sec),
                )
            return AccessControlResult(
                locked_out=False,
                rate_limited=False,
                current_count=int(count),
                limit=limit,
            )

        rem = await self.is_tenant_locked_out(tenant_id)
        if rem > 0:
            return AccessControlResult(
                locked_out=True,
                rate_limited=False,
                current_count=0,
                limit=limit,
                retry_after_seconds=rem,
            )
        rl = await self.check_rate_limit(tenant_id)
        return AccessControlResult(
            locked_out=False,
            rate_limited=not rl.allowed,
            current_count=rl.current_count,
            limit=rl.limit,
            retry_after_seconds=rl.retry_after_seconds,
        )

    # --- Policy Templates (Redis Hash + 5s local TTL read-through cache) ---

    async def get_template(self, template_id: str) -> PolicyTemplate | None:
        now = time.monotonic()
        cached = self._tpl_local_cache.get(template_id)
        if cached is not None and now < cached[0]:
            return cached[1]

        if self._using_redis and self._redis is not None:
            raw = await self._redis.hget("armor:templates", template_id)
            if raw is None:
                return None
            tpl = PolicyTemplate.model_validate_json(raw)
            self._tpl_local_cache[template_id] = (now + self._tpl_local_ttl_sec, tpl)
            return tpl
        return self._mem_templates.get(template_id)

    async def list_templates(self) -> list[PolicyTemplate]:
        if self._using_redis and self._redis is not None:
            raw_map = await self._redis.hgetall("armor:templates")
            return sorted(
                (PolicyTemplate.model_validate_json(v) for v in raw_map.values()),
                key=lambda t: t.template_id,
            )
        return sorted(self._mem_templates.values(), key=lambda t: t.template_id)

    async def upsert_template(self, template: PolicyTemplate) -> PolicyTemplate:
        self._tpl_local_cache.pop(template.template_id, None)
        existing = await self.get_template(template.template_id)
        if existing is not None:
            template = template.model_copy(update={"version": existing.version + 1})
        if self._using_redis and self._redis is not None:
            await self._redis.hset("armor:templates", template.template_id, template.model_dump_json())
            self._tpl_local_cache[template.template_id] = (
                time.monotonic() + self._tpl_local_ttl_sec,
                template,
            )
            return template
        self._mem_templates[template.template_id] = template
        return template

    # --- Audit Log, Decision Cache & Telemetry Counters (Pipelined 1 RTT) ---

    async def persist_screening_result(
        self,
        *,
        cache_key: str | None = None,
        cache_payload: dict[str, Any] | None = None,
        audit_entry: AuditEntry | None = None,
    ) -> None:
        """Pipeline decision cache write + metrics counters + audit stream in a single Redis RTT."""
        inc_fields: list[str] = []
        if audit_entry is not None:
            inc_fields = [
                "requests_total",
                f"direction:{audit_entry.direction}",
                f"decision:{audit_entry.decision.lower()}",
                "cache:hit" if audit_entry.cache_hit else "cache:miss",
            ]
            if audit_entry.injection_count > 0:
                inc_fields.append("findings:injection")
            if audit_entry.pii_count > 0:
                inc_fields.append("findings:pii")

        if self._using_redis and self._redis is not None:
            pipe = self._redis.pipeline(transaction=False)
            has_ops = False
            if cache_key and cache_payload is not None and self._settings.cache_enabled:
                serialized = json.dumps(cache_payload, separators=(",", ":"))
                pipe.setex(cache_key, self._settings.cache_ttl_seconds, serialized)
                has_ops = True
            if audit_entry is not None:
                for field in inc_fields:
                    pipe.hincrby("armor:metrics", field, 1)
                pipe.xadd(
                    "armor:audit",
                    {
                        "event_id": audit_entry.event_id,
                        "timestamp": audit_entry.timestamp,
                        "tenant_id": audit_entry.tenant_id,
                        "direction": audit_entry.direction,
                        "decision": audit_entry.decision,
                        "template_id": audit_entry.template_id,
                        "risk_score": str(audit_entry.risk_score),
                        "pii_count": str(audit_entry.pii_count),
                        "injection_count": str(audit_entry.injection_count),
                        "latency_ms": str(audit_entry.latency_ms),
                        "cache_hit": "1" if audit_entry.cache_hit else "0",
                        "block_reason": audit_entry.block_reason or "",
                    },
                    maxlen=self._settings.audit_stream_maxlen,
                    approximate=True,
                )
                has_ops = True
            if has_ops:
                await pipe.execute()
            return

        if cache_key and cache_payload is not None and self._settings.cache_enabled:
            await self.set_cached_decision(cache_key, cache_payload)
        if audit_entry is not None:
            for field in inc_fields:
                self._mem_counters[field] += 1
            self._mem_audit.appendleft(audit_entry)

    async def record_audit_and_metrics(self, entry: AuditEntry) -> None:
        """Write audit event + increment counters in a single Redis pipeline."""
        await self.persist_screening_result(audit_entry=entry)

    async def get_metrics(self) -> dict[str, int]:
        if self._using_redis and self._redis is not None:
            raw = await self._redis.hgetall("armor:metrics")
            return {k: int(v) for k, v in sorted(raw.items())}
        return dict(sorted(self._mem_counters.items()))

    async def get_recent_audit(self, limit: int = 50) -> list[AuditEntry]:
        limit = max(1, min(limit, 500))
        if self._using_redis and self._redis is not None:
            rows = await self._redis.xrevrange("armor:audit", count=limit)
            entries: list[AuditEntry] = []
            for _stream_id, data in rows:
                entries.append(
                    AuditEntry(
                        event_id=data.get("event_id", ""),
                        timestamp=data.get("timestamp", ""),
                        tenant_id=data.get("tenant_id", ""),
                        direction=data.get("direction", ""),
                        decision=data.get("decision", ""),
                        template_id=data.get("template_id", ""),
                        risk_score=float(data.get("risk_score", 0.0)),
                        pii_count=int(data.get("pii_count", 0)),
                        injection_count=int(data.get("injection_count", 0)),
                        latency_ms=float(data.get("latency_ms", 0.0)),
                        cache_hit=data.get("cache_hit") == "1",
                        block_reason=data.get("block_reason") or None,
                    )
                )
            return entries
        return list(self._mem_audit)[:limit]
