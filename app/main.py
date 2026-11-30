"""FastAPI application for the Model Armor Multi-Cloud & Multi-Model LLM Security Gateway."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

from app import __version__
from app.config import Settings, get_settings
from app.engine.pipeline import GuardrailPipeline, TemplateNotFoundError
from app.engine.streaming import StreamingGuardrailScanner
from app.observability.prometheus import PrometheusRegistry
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
    ProvidersStatusResponse,
    RoutingMetadata,
    SanitizePromptRequest,
    SanitizeResponseRequest,
    ScreeningReport,
)
from app.storage.redis_store import GuardrailStore
from app.upstream.client import UpstreamClient, create_upstream_client
from app.upstream.router import AllProvidersFailedError, MultiCloudModelRouter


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
        prometheus = PrometheusRegistry()
        upstream = create_upstream_client(cfg)
        pipeline = GuardrailPipeline(cfg, store, prometheus=prometheus)

        app.state.settings = cfg
        app.state.store = store
        app.state.upstream = upstream
        app.state.pipeline = pipeline
        app.state.prometheus = prometheus
        try:
            yield
        finally:
            await upstream.close()
            await store.close()

    app = FastAPI(
        title=cfg.app_name,
        version=__version__,
        description=(
            "Distributed multi-cloud & multi-model Model Armor-style LLM security gateway: "
            "prompt injection defense, PII/secret redaction, real-time SSE streaming guardrails, "
            "circuit-breaking cross-cloud failover (GCP Vertex, AWS Bedrock, Azure OpenAI), "
            "Redis Lua access control, and Prometheus observability."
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

    @app.get("/v1/providers/status", response_model=ProvidersStatusResponse, tags=["routing"])
    async def providers_status(request: Request) -> ProvidersStatusResponse:
        settings_obj: Settings = request.app.state.settings
        upstream: UpstreamClient = request.app.state.upstream
        if isinstance(upstream, MultiCloudModelRouter):
            return ProvidersStatusResponse(
                failover_enabled=settings_obj.multi_cloud_failover_enabled,
                default_chain=upstream.default_chain,
                providers=upstream.get_status(),
            )
        return ProvidersStatusResponse(
            failover_enabled=False,
            default_chain=[settings_obj.upstream_provider],
            providers=[],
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
        if report.degraded:
            response.headers["X-Armor-Degraded"] = "true"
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
        if report.degraded:
            response.headers["X-Armor-Degraded"] = "true"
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
        """OpenAI-compatible multi-cloud LLM proxy with bidirectional + streaming guardrails."""
        t_start = time.perf_counter()
        tenant_id = _resolve_tenant(request, x_tenant_id, x_api_key)
        await _enforce_access_controls(request, response, tenant_id)

        pipeline: GuardrailPipeline = request.app.state.pipeline
        upstream: UpstreamClient = request.app.state.upstream
        prometheus: PrometheusRegistry = request.app.state.prometheus
        settings_obj: Settings = request.app.state.settings
        request_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"

        # Extract user messages and untrusted tool outputs for ingress screening
        user_messages = [m for m in payload.messages if m.role == "user"]
        tool_contexts = [m.content for m in payload.messages if m.role == "tool"]
        system_messages = [m.content for m in payload.messages if m.role == "system"]
        combined_user_text = "\n".join(m.content for m in user_messages) if user_messages else ""

        if not combined_user_text and not tool_contexts:
            raise HTTPException(
                status_code=400, detail="At least one user or tool message is required."
            )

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
        tpl = await pipeline.resolve_template(payload.template_id)
        if input_report.was_redacted and len(user_messages) == 1:
            for msg in payload.messages:
                if msg.role == "user":
                    forwarded_messages.append(
                        ChatMessage(role="user", content=input_report.sanitized_text)
                    )
                else:
                    forwarded_messages.append(msg)
        elif input_report.was_redacted:
            pii_detector = pipeline._pii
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

        sys_fp = system_messages[0][:80] if system_messages and len(system_messages[0]) >= 16 else None

        # --- Real-Time Streaming SSE Path ---
        if payload.stream:
            routing_meta: RoutingMetadata | None = None
            try:
                if isinstance(upstream, MultiCloudModelRouter):
                    token_iter, routing_meta = await upstream.open_stream_routed(
                        model=payload.model,
                        messages=forwarded_messages,
                        temperature=payload.temperature,
                        max_tokens=payload.max_tokens,
                        preferred_provider=payload.provider,
                        fallback_providers=payload.fallback_providers,
                    )
                    if routing_meta.fallback_used:
                        prometheus.observe_failover(
                            routing_meta.selected_provider, routing_meta.cloud
                        )
                else:
                    raw_text = await upstream.generate(
                        model=payload.model,
                        messages=forwarded_messages,
                        temperature=payload.temperature,
                        max_tokens=payload.max_tokens,
                    )

                    async def _chunked(text: str) -> AsyncIterator[str]:
                        for i in range(0, len(text), 16):
                            yield text[i : i + 16]

                    token_iter = _chunked(raw_text)
            except AllProvidersFailedError as exc:
                raise HTTPException(
                    status_code=503,
                    detail={
                        "error": "all_upstream_providers_unavailable",
                        "attempts": exc.attempts,
                        "provider_errors": exc.errors,
                    },
                ) from exc

            scanner = StreamingGuardrailScanner(
                template=tpl,
                injection_detector=pipeline._injection,
                pii_detector=pipeline._pii,
                system_prompt_fingerprint=sys_fp,
                holdback_chars=settings_obj.stream_holdback_chars,
                overlap_chars=settings_obj.stream_overlap_chars,
            )

            created_ts = int(time.time())

            async def _sse_generator() -> AsyncIterator[str]:
                aborted = False
                try:
                    async for raw_chunk in token_iter:
                        ev = scanner.process_chunk(raw_chunk)
                        if ev.blocked:
                            aborted = True
                            abort_frame = {
                                "id": request_id,
                                "object": "chat.completion.chunk",
                                "created": created_ts,
                                "model": payload.model,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {},
                                        "finish_reason": "content_filter",
                                    }
                                ],
                                "armor": {
                                    "decision": "BLOCK",
                                    "reason": ev.block_reason,
                                    "routing": (
                                        routing_meta.model_dump(mode="json")
                                        if routing_meta
                                        else None
                                    ),
                                },
                            }
                            yield f"data: {json.dumps(abort_frame)}\n\n"
                            yield "data: [DONE]\n\n"
                            return
                        if ev.delta_text:
                            frame = {
                                "id": request_id,
                                "object": "chat.completion.chunk",
                                "created": created_ts,
                                "model": payload.model,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {"content": ev.delta_text},
                                        "finish_reason": None,
                                    }
                                ],
                            }
                            yield f"data: {json.dumps(frame)}\n\n"

                    tail_ev = scanner.flush()
                    if tail_ev.blocked:
                        aborted = True
                        abort_frame = {
                            "id": request_id,
                            "object": "chat.completion.chunk",
                            "created": created_ts,
                            "model": payload.model,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {},
                                    "finish_reason": "content_filter",
                                }
                            ],
                            "armor": {
                                "decision": "BLOCK",
                                "reason": tail_ev.block_reason,
                                "routing": (
                                    routing_meta.model_dump(mode="json")
                                    if routing_meta
                                    else None
                                ),
                            },
                        }
                        yield f"data: {json.dumps(abort_frame)}\n\n"
                        yield "data: [DONE]\n\n"
                        return

                    if tail_ev.delta_text:
                        frame = {
                            "id": request_id,
                            "object": "chat.completion.chunk",
                            "created": created_ts,
                            "model": payload.model,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"content": tail_ev.delta_text},
                                    "finish_reason": None,
                                }
                            ],
                        }
                        yield f"data: {json.dumps(frame)}\n\n"

                    done_frame = {
                        "id": request_id,
                        "object": "chat.completion.chunk",
                        "created": created_ts,
                        "model": payload.model,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "armor": {
                            "decision": scanner.build_report().decision.value,
                            "chunks_inspected": scanner.chunks_inspected,
                            "routing": (
                                routing_meta.model_dump(mode="json") if routing_meta else None
                            ),
                        },
                    }
                    yield f"data: {json.dumps(done_frame)}\n\n"
                    yield "data: [DONE]\n\n"
                finally:
                    out_report = scanner.build_report()
                    prometheus.observe_stream(aborted=aborted)
                    prometheus.observe_screening(
                        direction="stream",
                        decision=out_report.decision.value,
                        latency_ms=out_report.latency_ms,
                        cache_hit=False,
                    )
                    try:
                        await pipeline._record_event(tenant_id, out_report)
                    except Exception:
                        pass

            stream_headers = {
                "Cache-Control": "no-cache",
                "X-Armor-Stream": "true",
                "X-Armor-Decision": "STREAMING",
            }
            if routing_meta is not None:
                stream_headers["X-Armor-Provider"] = routing_meta.selected_provider
                stream_headers["X-Armor-Cloud"] = routing_meta.cloud
                stream_headers["X-Armor-Failover"] = "true" if routing_meta.fallback_used else "false"
            return StreamingResponse(
                _sse_generator(),
                media_type="text/event-stream",
                headers=stream_headers,
            )

        # --- Unary (Non-Streaming) Multi-Cloud Routed Path ---
        t_up = time.perf_counter()
        routing_meta = None
        try:
            if isinstance(upstream, MultiCloudModelRouter):
                routed = await upstream.generate_routed(
                    model=payload.model,
                    messages=forwarded_messages,
                    temperature=payload.temperature,
                    max_tokens=payload.max_tokens,
                    preferred_provider=payload.provider,
                    fallback_providers=payload.fallback_providers,
                )
                raw_output = routed.text
                routing_meta = routed.routing
                if routing_meta.fallback_used:
                    prometheus.observe_failover(
                        routing_meta.selected_provider, routing_meta.cloud
                    )
            else:
                raw_output = await upstream.generate(
                    model=payload.model,
                    messages=forwarded_messages,
                    temperature=payload.temperature,
                    max_tokens=payload.max_tokens,
                )
        except AllProvidersFailedError as exc:
            raise HTTPException(
                status_code=503,
                detail={
                    "error": "all_upstream_providers_unavailable",
                    "attempts": exc.attempts,
                    "provider_errors": exc.errors,
                },
            ) from exc
        upstream_ms = round((time.perf_counter() - t_up) * 1000.0, 3)

        # Egress screening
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
            block_headers = {
                "X-Armor-Decision": "BLOCK",
                "X-Armor-Cache": "HIT" if output_report.cache_hit else "MISS",
                "X-Armor-Latency-Ms": f"{overhead_ms:.3f}",
            }
            if routing_meta is not None:
                block_headers["X-Armor-Provider"] = routing_meta.selected_provider
                block_headers["X-Armor-Cloud"] = routing_meta.cloud
                block_headers["X-Armor-Failover"] = "true" if routing_meta.fallback_used else "false"
            return JSONResponse(
                status_code=422,
                headers=block_headers,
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
                        routing=routing_meta,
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
        if routing_meta is not None:
            response.headers["X-Armor-Provider"] = routing_meta.selected_provider
            response.headers["X-Armor-Cloud"] = routing_meta.cloud
            response.headers["X-Armor-Failover"] = "true" if routing_meta.fallback_used else "false"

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
                routing=routing_meta,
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

    @app.get("/metrics", response_class=PlainTextResponse, tags=["observability"])
    async def prometheus_metrics(request: Request) -> PlainTextResponse:
        prometheus: PrometheusRegistry = request.app.state.prometheus
        upstream: UpstreamClient = request.app.state.upstream
        statuses = upstream.get_status() if isinstance(upstream, MultiCloudModelRouter) else ()
        return PlainTextResponse(
            content=prometheus.render(statuses),
            media_type="text/plain; version=0.0.4; charset=utf-8",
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
