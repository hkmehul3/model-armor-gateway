"""Core Model Armor screening pipeline orchestrating normalization, injection defense,
PII/secret inspection & redaction, Redis caching, strikes, and audit logging.
"""

from __future__ import annotations

import hashlib
import time
import uuid
from datetime import datetime, timezone

from app.config import Settings
from app.detectors.injection import InjectionDetector
from app.detectors.normalizer import normalize_text
from app.detectors.pii import PIIDetector
from app.schemas import (
    CONFIDENCE_THRESHOLDS,
    AuditEntry,
    Direction,
    FilterMatchState,
    FilterResult,
    GuardrailDecision,
    PIIAction,
    PolicyTemplate,
    ScreeningReport,
)
from app.storage.redis_store import DEFAULT_TEMPLATES, GuardrailStore


class TemplateNotFoundError(KeyError):
    """Raised when a caller requests an unknown policy template ID."""


class GuardrailPipeline:
    """Executes ingress (prompt) and egress (response) security screening."""

    def __init__(
        self,
        settings: Settings,
        store: GuardrailStore,
        injection_detector: InjectionDetector | None = None,
        pii_detector: PIIDetector | None = None,
    ) -> None:
        self._settings = settings
        self._store = store
        self._injection = injection_detector or InjectionDetector()
        self._pii = pii_detector or PIIDetector()

    async def resolve_template(self, template_id: str | None) -> PolicyTemplate:
        tid = template_id or self._settings.default_template_id
        tpl = await self._store.get_template(tid)
        if tpl is not None:
            return tpl
        if tid in DEFAULT_TEMPLATES:
            return DEFAULT_TEMPLATES[tid]
        raise TemplateNotFoundError(f"Policy template '{tid}' not found")

    @staticmethod
    def _build_cache_key(
        direction: Direction,
        template: PolicyTemplate,
        text: str,
        extra_hash_material: str = "",
    ) -> str:
        hasher = hashlib.sha256()
        hasher.update(text.encode("utf-8"))
        if extra_hash_material:
            hasher.update(b"\x00")
            hasher.update(extra_hash_material.encode("utf-8"))
        digest = hasher.hexdigest()
        return f"armor:cache:{direction.value}:{template.template_id}:v{template.version}:{digest}"

    async def screen(
        self,
        text: str,
        direction: Direction,
        *,
        tenant_id: str = "anonymous",
        template_id: str | None = None,
        context_docs: list[str] | None = None,
        system_prompt_fingerprint: str | None = None,
        bypass_cache: bool = False,
        record_audit: bool = True,
    ) -> ScreeningReport:
        """Run full guardrail screening on an input prompt or model response."""
        t0 = time.perf_counter()
        template = await self.resolve_template(template_id)

        extra_material = ""
        if context_docs:
            extra_material = "\n---\n".join(context_docs)
        if system_prompt_fingerprint:
            extra_material += f"\n#FP:{system_prompt_fingerprint}"

        cache_key = self._build_cache_key(direction, template, text, extra_material)

        # 1. Fast-path Redis decision cache lookup
        if not bypass_cache:
            cached = await self._store.get_cached_decision(cache_key)
            if cached is not None:
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                report = ScreeningReport.model_validate(
                    {**cached, "cache_hit": True, "latency_ms": elapsed_ms}
                )
                if record_audit:
                    await self._record_event(tenant_id, report)
                if (
                    direction == Direction.INPUT
                    and report.decision == GuardrailDecision.BLOCK
                    and report.injection_filter.match_state == FilterMatchState.MATCH_FOUND
                ):
                    await self._store.record_adversarial_strike(tenant_id)
                return report

        # 2. Normalization & Injection / Leakage Inspection
        norm = normalize_text(text)
        injection_score = 0.0
        injection_findings = []
        deobf_layers = list(norm.layers)

        if template.injection_enabled:
            injection_score, injection_findings, _ = self._injection.inspect(
                text,
                direction=direction,
                normalized=norm,
                system_prompt_fingerprint=system_prompt_fingerprint,
            )

            # Screen RAG / retrieved context chunks for indirect prompt injection
            if direction == Direction.INPUT and context_docs:
                for idx, doc in enumerate(context_docs):
                    doc_score, doc_findings, doc_norm = self._injection.inspect(
                        doc, direction=Direction.INPUT
                    )
                    if doc_findings:
                        for f in doc_findings:
                            injection_findings.append(
                                f.model_copy(
                                    update={
                                        "obfuscation_layer": f"context[{idx}]:{f.obfuscation_layer}"
                                    }
                                )
                            )
                        # Combine via noisy-OR
                        injection_score = round(
                            1.0 - (1.0 - injection_score) * (1.0 - doc_score), 4
                        )
                        for layer in doc_norm.layers:
                            if layer not in deobf_layers:
                                deobf_layers.append(layer)

        threshold = CONFIDENCE_THRESHOLDS[template.injection_confidence_threshold]
        injection_matched = injection_score >= threshold and len(injection_findings) > 0

        # 3. PII & Secrets Inspection
        pii_action = (
            template.pii_input_action
            if direction == Direction.INPUT
            else template.pii_output_action
        )
        pii_findings = []
        if pii_action != PIIAction.DISABLED:
            pii_findings = self._pii.inspect(text, entity_types=template.pii_entity_types)

        pii_matched = len(pii_findings) > 0
        pii_risk = max((f.confidence for f in pii_findings), default=0.0)

        # 4. Synthesize Guardrail Decision (BLOCK > REDACT > ALLOW)
        decision = GuardrailDecision.ALLOW
        sanitized_text = text
        was_redacted = False
        block_reasons: list[str] = []

        if injection_matched:
            should_block_injection = template.block_on_injection
            if direction == Direction.OUTPUT:
                categories = {f.category for f in injection_findings}
                if "data_exfiltration" in categories and template.output_exfil_block:
                    should_block_injection = True
                elif "system_prompt_leakage" in categories and template.system_prompt_leak_block:
                    should_block_injection = True
                else:
                    should_block_injection = template.block_on_injection

            if should_block_injection:
                decision = GuardrailDecision.BLOCK
                top_cats = sorted({f.category for f in injection_findings})
                block_reasons.append(
                    f"prompt_injection_detected({','.join(top_cats)};score={injection_score:.2f})"
                )

        if pii_matched:
            if pii_action == PIIAction.BLOCK:
                decision = GuardrailDecision.BLOCK
                pii_types = sorted({f.entity_type for f in pii_findings})
                block_reasons.append(f"sensitive_data_detected({','.join(pii_types)})")
            elif pii_action == PIIAction.REDACT:
                sanitized_text = self._pii.redact(text, pii_findings)
                was_redacted = True
                if decision != GuardrailDecision.BLOCK:
                    decision = GuardrailDecision.REDACT

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        report = ScreeningReport(
            decision=decision,
            direction=direction,
            template_id=template.template_id,
            template_version=template.version,
            sanitized_text="" if decision == GuardrailDecision.BLOCK else sanitized_text,
            was_redacted=was_redacted,
            cache_hit=False,
            latency_ms=elapsed_ms,
            injection_filter=FilterResult(
                match_state=(
                    FilterMatchState.MATCH_FOUND
                    if injection_matched
                    else FilterMatchState.NO_MATCH_FOUND
                ),
                risk_score=injection_score,
                findings_count=len(injection_findings),
            ),
            pii_filter=FilterResult(
                match_state=(
                    FilterMatchState.MATCH_FOUND
                    if pii_matched
                    else FilterMatchState.NO_MATCH_FOUND
                ),
                risk_score=round(pii_risk, 4),
                findings_count=len(pii_findings),
            ),
            injection_findings=injection_findings,
            pii_findings=pii_findings,
            deobfuscation_layers=deobf_layers,
            block_reason="; ".join(block_reasons) if block_reasons else None,
        )

        # 5. Persist cache + audit telemetry in a single pipelined Redis RTT
        audit_entry = self._build_audit_entry(tenant_id, report) if record_audit else None
        await self._store.persist_screening_result(
            cache_key=None if bypass_cache else cache_key,
            cache_payload=None if bypass_cache else report.model_dump(mode="json"),
            audit_entry=audit_entry,
        )

        if (
            direction == Direction.INPUT
            and decision == GuardrailDecision.BLOCK
            and injection_matched
        ):
            await self._store.record_adversarial_strike(tenant_id)

        return report

    @staticmethod
    def _build_audit_entry(tenant_id: str, report: ScreeningReport) -> AuditEntry:
        return AuditEntry(
            event_id=uuid.uuid4().hex[:16],
            timestamp=datetime.now(timezone.utc).isoformat(),
            tenant_id=tenant_id,
            direction=report.direction.value,
            decision=report.decision.value,
            template_id=report.template_id,
            risk_score=max(report.injection_filter.risk_score, report.pii_filter.risk_score),
            pii_count=report.pii_filter.findings_count,
            injection_count=report.injection_filter.findings_count,
            latency_ms=report.latency_ms,
            cache_hit=report.cache_hit,
            block_reason=report.block_reason,
        )

    async def _record_event(self, tenant_id: str, report: ScreeningReport) -> None:
        await self._store.record_audit_and_metrics(self._build_audit_entry(tenant_id, report))
