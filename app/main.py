"""FastAPI application for the Model Armor LLM Security Gateway."""

from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse

from app import __version__
from app.config import Settings, get_settings
from app.engine.pipeline import GuardrailPipeline, TemplateNotFoundError
from app.schemas import (
    ArmorGatewayMetadata,
    AuditEntry,
    ChatChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    Direction,
    GuardrailDecision,
    HealthResponse,
    MetricsResponse,
    PolicyTemplate,
    SanitizePromptRequest,
    SanitizeResponseRequest,
    ScreeningReport,
)
from app.storage.redis_store import GuardrailStore
from app.upstream.client import UpstreamClient, create_upstream_client


def _resolve_tenant(
    request: Request,
    x_tenant_id: str | None,
    x_api_key: str | None,
) -> str:
    if x_tenant_id:
        return x_tenant_id.strip()[:64]
    if x_api_key:
        return f"key:{x_api_key.strip()[:24]}"
    if request.client and request.client.host:
        return f"ip:{request.client.host}"
    return "anonymous"


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        store = GuardrailStore(cfg)
        await store.connect()
        upstream = create_upstream_client(cfg)
        pipeline = GuardrailPipeline(cfg, store)

        app.state.settings = cfg
        app.state.store = store
        app.state.upstream = upstream
        app.state.pipeline = pipeline
        try:
            yield
        finally:
            await upstream.close()
            await store.close()

    app = FastAPI(
        title=cfg.app_name,
        version=__version__,
        description=(
            "Low-latency Model Armor-style LLM security gateway for prompt injection defense, "
            "PII/secret screening & redaction, Redis caching/rate-limiting, and output guardrails."
        ),
        lifespan=lifespan,
    )

    async def _enforce_access_controls(
        request: Request,
        response: Response,
        tenant_id: str,
    ) -> None:
        store: GuardrailStore = request.app.state.store
        ac = await store.check_access_controls(tenant_id)

        if ac.locked_out:
            raise HTTPException(
                status_code=403,
                detail={
                    "error": "tenant_temporarily_locked",
                    "message": "Tenant temporarily locked due to repeated prompt injection attempts.",
                    "retry_after_seconds": ac.retry_after_seconds,
                },
                headers={
                    "Retry-After": str(ac.retry_after_seconds),
                    "X-Armor-Decision": "LOCKED",
                },
            )

        response.headers["X-RateLimit-Limit"] = str(ac.limit)
        response.headers["X-RateLimit-Remaining"] = str(max(0, ac.limit - ac.current_count))
        if ac.rate_limited:
            raise HTTPException(
                status_code=429,
                detail={
                    "error": "rate_limit_exceeded",
                    "message": "Sliding-window rate limit exceeded.",
                    "retry_after_seconds": ac.retry_after_seconds,
                },
                headers={
                    "Retry-After": str(ac.retry_after_seconds),
                    "X-Armor-Decision": "RATE_LIMITED",
                },
            )

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    async def health(request: Request) -> HealthResponse:
        store: GuardrailStore = request.app.state.store
        settings_obj: Settings = request.app.state.settings
        return HealthResponse(
            status="ok",
            redis_connected=store.is_redis_connected,
            storage_backend=store.backend_name,
            upstream_provider=settings_obj.upstream_provider,
            version=__version__,
        )

    @app.post("/v1/sanitize/prompt", response_model=ScreeningReport, tags=["guardrails"])
    async def sanitize_prompt(
        payload: SanitizePromptRequest,
        request: Request,
        response: Response,
        x_tenant_id: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None),
    ) -> ScreeningReport:
        """Screen an inbound user prompt (and optional RAG context) before reaching an LLM."""
        tenant_id = _resolve_tenant(request, x_tenant_id, x_api_key)
        await _enforce_access_controls(request, response, tenant_id)

        pipeline: GuardrailPipeline = request.app.state.pipeline
        try:
            report = await pipeline.screen(
                payload.text,
                Direction.INPUT,
                tenant_id=tenant_id,
                template_id=payload.template_id,
                context_docs=payload.context or None,
                bypass_cache=payload.bypass_cache,
            )
        except TemplateNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        response.headers["X-Armor-Decision"] = report.decision.value
        response.headers["X-Armor-Cache"] = "HIT" if report.cache_hit else "MISS"
        response.headers["X-Armor-Latency-Ms"] = f"{report.latency_ms:.3f}"
        return report

    @app.post("/v1/sanitize/response", response_model=ScreeningReport, tags=["guardrails"])
    async def sanitize_response(
        payload: SanitizeResponseRequest,
        request: Request,
        response: Response,
        x_tenant_id: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None),
    ) -> ScreeningReport:
        """Screen an outbound LLM response for PII/secret leakage, exfil links, and prompt leaks."""
        tenant_id = _resolve_tenant(request, x_tenant_id, x_api_key)
        await _enforce_access_controls(request, response, tenant_id)

        pipeline: GuardrailPipeline = request.app.state.pipeline
        try:
            report = await pipeline.screen(
                payload.text,
                Direction.OUTPUT,
                tenant_id=tenant_id,
                template_id=payload.template_id,
                system_prompt_fingerprint=payload.system_prompt_fingerprint,
                bypass_cache=payload.bypass_cache,
            )
        except TemplateNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        response.headers["X-Armor-Decision"] = report.decision.value
        response.headers["X-Armor-Cache"] = "HIT" if report.cache_hit else "MISS"
        response.headers["X-Armor-Latency-Ms"] = f"{report.latency_ms:.3f}"
        return report

    @app.post(
        "/v1/chat/completions",
        response_model=ChatCompletionResponse,
        tags=["gateway"],
    )
    async def chat_completions(
        payload: ChatCompletionRequest,
        request: Request,
        response: Response,
        x_tenant_id: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None),
    ):
        """OpenAI-compatible LLM proxy protected by bidirectional Model Armor guardrails."""
        t_start = time.perf_counter()
        tenant_id = _resolve_tenant(request, x_tenant_id, x_api_key)
        await _enforce_access_controls(request, response, tenant_id)

        pipeline: GuardrailPipeline = request.app.state.pipeline
        upstream: UpstreamClient = request.app.state.upstream
        request_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"

        # Extract user messages and untrusted tool outputs for ingress screening
        user_messages = [m for m in payload.messages if m.role == "user"]
        tool_contexts = [m.content for m in payload.messages if m.role == "tool"]
        system_messages = [m.content for m in payload.messages if m.role == "system"]
        combined_user_text = "\n".join(m.content for m in user_messages) if user_messages else ""

        if not combined_user_text and not tool_contexts:
            raise HTTPException(status_code=400, detail="At least one user or tool message is required.")

        screen_target = combined_user_text or tool_contexts[0]
        extra_ctx = tool_contexts if combined_user_text else tool_contexts[1:]

        try:
            input_report = await pipeline.screen(
                screen_target,
                Direction.INPUT,
                tenant_id=tenant_id,
                template_id=payload.template_id,
                context_docs=extra_ctx or None,
                bypass_cache=payload.bypass_cache,
            )
        except TemplateNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        if input_report.decision == GuardrailDecision.BLOCK:
            overhead_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
            return JSONResponse(
                status_code=400,
                headers={
                    "X-Armor-Decision": "BLOCK",
                    "X-Armor-Cache": "HIT" if input_report.cache_hit else "MISS",
                    "X-Armor-Latency-Ms": f"{overhead_ms:.3f}",
                },
                content={
                    "error": {
                        "type": "guardrail_input_blocked",
                        "message": "Request blocked by Model Armor input guardrails.",
                        "reason": input_report.block_reason,
                    },
                    "armor": ArmorGatewayMetadata(
                        request_id=request_id,
                        template_id=input_report.template_id,
                        input_report=input_report,
                        output_report=None,
                        total_gateway_overhead_ms=overhead_ms,
                        upstream_latency_ms=0.0,
                    ).model_dump(mode="json"),
                },
            )

        # Build sanitized messages for upstream (redact PII in user messages if needed)
        forwarded_messages: list[ChatMessage] = []
        if input_report.was_redacted and len(user_messages) == 1:
            for msg in payload.messages:
                if msg.role == "user":
                    forwarded_messages.append(
                        ChatMessage(role="user", content=input_report.sanitized_text)
                    )
                else:
                    forwarded_messages.append(msg)
        elif input_report.was_redacted:
            # Redact each user message individually so multi-turn structure is preserved
            pii_detector = pipeline._pii
            tpl = await pipeline.resolve_template(payload.template_id)
            for msg in payload.messages:
                if msg.role == "user":
                    f_list = pii_detector.inspect(msg.content, entity_types=tpl.pii_entity_types)
                    forwarded_messages.append(
                        ChatMessage(role="user", content=pii_detector.redact(msg.content, f_list))
                    )
                else:
                    forwarded_messages.append(msg)
        else:
            forwarded_messages = list(payload.messages)

        # Call upstream LLM
        t_up = time.perf_counter()
        raw_output = await upstream.generate(
            model=payload.model,
            messages=forwarded_messages,
            temperature=payload.temperature,
            max_tokens=payload.max_tokens,
        )
        upstream_ms = round((time.perf_counter() - t_up) * 1000.0, 3)

        # Egress screening (include system prompt fingerprint if a system message was present)
        sys_fp = system_messages[0][:80] if system_messages and len(system_messages[0]) >= 16 else None
        output_report = await pipeline.screen(
            raw_output,
            Direction.OUTPUT,
            tenant_id=tenant_id,
            template_id=payload.template_id,
            system_prompt_fingerprint=sys_fp,
            bypass_cache=payload.bypass_cache,
        )

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
        overhead_ms = round(max(0.0, total_ms - upstream_ms), 3)

        if output_report.decision == GuardrailDecision.BLOCK:
            return JSONResponse(
                status_code=422,
                headers={
                    "X-Armor-Decision": "BLOCK",
                    "X-Armor-Cache": "HIT" if output_report.cache_hit else "MISS",
                    "X-Armor-Latency-Ms": f"{overhead_ms:.3f}",
                },
                content={
                    "error": {
                        "type": "guardrail_output_blocked",
                        "message": "Model response blocked by Model Armor output guardrails.",
                        "reason": output_report.block_reason,
                    },
                    "armor": ArmorGatewayMetadata(
                        request_id=request_id,
                        template_id=output_report.template_id,
                        input_report=input_report,
                        output_report=output_report,
                        total_gateway_overhead_ms=overhead_ms,
                        upstream_latency_ms=upstream_ms,
                    ).model_dump(mode="json"),
                },
            )

        final_decision = (
            GuardrailDecision.REDACT
            if (input_report.was_redacted or output_report.was_redacted)
            else GuardrailDecision.ALLOW
        )
        response.headers["X-Armor-Decision"] = final_decision.value
        response.headers["X-Armor-Cache"] = "HIT" if input_report.cache_hit else "MISS"
        response.headers["X-Armor-Latency-Ms"] = f"{overhead_ms:.3f}"

        return ChatCompletionResponse(
            id=request_id,
            created=int(time.time()),
            model=payload.model,
            choices=[
                ChatChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content=output_report.sanitized_text),
                    finish_reason="stop",
                )
            ],
            armor=ArmorGatewayMetadata(
                request_id=request_id,
                template_id=input_report.template_id,
                input_report=input_report,
                output_report=output_report,
                total_gateway_overhead_ms=overhead_ms,
                upstream_latency_ms=upstream_ms,
            ),
        )

    @app.get("/v1/templates", response_model=list[PolicyTemplate], tags=["policies"])
    async def list_templates(request: Request) -> list[PolicyTemplate]:
        store: GuardrailStore = request.app.state.store
        return await store.list_templates()

    @app.put("/v1/templates/{template_id}", response_model=PolicyTemplate, tags=["policies"])
    async def upsert_template(
        template_id: str,
        template: PolicyTemplate,
        request: Request,
    ) -> PolicyTemplate:
        if template.template_id != template_id:
            raise HTTPException(
                status_code=400,
                detail="Path template_id must match payload template_id.",
            )
        store: GuardrailStore = request.app.state.store
        return await store.upsert_template(template)

    @app.get("/v1/metrics", response_model=MetricsResponse, tags=["observability"])
    async def get_metrics(request: Request) -> MetricsResponse:
        store: GuardrailStore = request.app.state.store
        counters = await store.get_metrics()
        templates = await store.list_templates()
        return MetricsResponse(
            storage_backend=store.backend_name,
            counters=counters,
            active_templates=[t.template_id for t in templates],
        )

    @app.get("/v1/audit/recent", response_model=list[AuditEntry], tags=["observability"])
    async def get_recent_audit(
        request: Request,
        limit: int = Query(default=50, ge=1, le=500),
    ) -> list[AuditEntry]:
        store: GuardrailStore = request.app.state.store
        return await store.get_recent_audit(limit=limit)

    return app


app = create_app()
