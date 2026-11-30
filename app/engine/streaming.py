"""Real-time SSE streaming output guardrail scanner with sliding-window boundary overlap.

Prevents secrets, PII, exfiltration beacons, or system-prompt leaks split across
arbitrary LLM token boundaries from reaching clients unscreened.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from app.detectors.injection import InjectionDetector
from app.detectors.pii import PIIDetector
from app.schemas import (
    CONFIDENCE_THRESHOLDS,
    Direction,
    FilterMatchState,
    FilterResult,
    GuardrailDecision,
    InjectionFinding,
    PIIAction,
    PIIFinding,
    PolicyTemplate,
    ScreeningReport,
)


@dataclass(slots=True)
class StreamEmitEvent:
    """Result of processing a single upstream token chunk or final flush."""

    delta_text: str = ""
    blocked: bool = False
    was_redacted: bool = False
    block_reason: str | None = None


@dataclass
class StreamingGuardrailScanner:
    """Incremental sliding-window guardrail inspector for SSE token streams.

    Maintains:
    - `pending`: un-emitted tail buffer held back by `holdback_chars` so split PII/keys
      (e.g., `"123-"` + `"45-6789"`) are inspected & redacted before flushing.
    - `overlap_context`: rolling window of previously emitted text + pending buffer
      (`overlap_chars`) so multi-chunk exfiltration URLs or system-prompt leaks are caught
      even when spanning chunk boundaries.
    """

    template: PolicyTemplate
    injection_detector: InjectionDetector
    pii_detector: PIIDetector
    system_prompt_fingerprint: str | None = None
    holdback_chars: int = 48
    overlap_chars: int = 128

    _pending: str = field(default="", init=False)
    _emitted_tail: str = field(default="", init=False)
    _emitted_full: list[str] = field(default_factory=list, init=False)
    _started_at: float = field(default_factory=time.perf_counter, init=False)
    _chunks_inspected: int = field(default=0, init=False)
    _was_redacted: bool = field(default=False, init=False)
    _blocked: bool = field(default=False, init=False)
    _block_reason: str | None = field(default=None, init=False)
    _max_injection_score: float = field(default=0.0, init=False)
    _injection_findings: list[InjectionFinding] = field(default_factory=list, init=False)
    _pii_findings: list[PIIFinding] = field(default_factory=list, init=False)

    @property
    def chunks_inspected(self) -> int:
        return self._chunks_inspected

    def _check_block_signals(self, window_text: str) -> str | None:
        if not window_text:
            return None
        if self.template.injection_enabled:
            score, findings, _ = self.injection_detector.inspect(
                window_text,
                direction=Direction.OUTPUT,
                system_prompt_fingerprint=self.system_prompt_fingerprint,
            )
            threshold = CONFIDENCE_THRESHOLDS[self.template.injection_confidence_threshold]
            if score >= threshold and findings:
                self._max_injection_score = max(self._max_injection_score, score)
                self._injection_findings.extend(findings)
                categories = {f.category for f in findings}
                should_block = self.template.block_on_injection
                if "data_exfiltration" in categories and self.template.output_exfil_block:
                    should_block = True
                elif "system_prompt_leakage" in categories and self.template.system_prompt_leak_block:
                    should_block = True

                if should_block:
                    top_cats = sorted(categories)
                    return f"stream_output_blocked({','.join(top_cats)};score={score:.2f})"
        return None

    def _apply_pii_policy(self, text: str) -> tuple[str, bool, str | None]:
        action = self.template.pii_output_action
        if action == PIIAction.DISABLED or not text:
            return text, False, None

        findings = self.pii_detector.inspect(text, entity_types=self.template.pii_entity_types)
        if not findings:
            return text, False, None

        self._pii_findings.extend(findings)
        if action == PIIAction.BLOCK:
            pii_types = sorted({f.entity_type for f in findings})
            return "", False, f"stream_sensitive_data_blocked({','.join(pii_types)})"
        if action == PIIAction.REDACT:
            redacted = self.pii_detector.redact(text, findings)
            self._was_redacted = True
            return redacted, True, None
        return text, False, None

    def process_chunk(self, chunk: str) -> StreamEmitEvent:
        """Ingest one upstream token chunk and emit only the verified safe prefix."""
        if self._blocked:
            return StreamEmitEvent(blocked=True, block_reason=self._block_reason)

        self._chunks_inspected += 1
        self._pending += chunk

        # 1. Inspect sliding overlap window (recent emitted tail + entire pending buffer)
        window = (self._emitted_tail + self._pending)[-(self.overlap_chars + len(self._pending)) :]
        block_reason = self._check_block_signals(window)
        if block_reason:
            self._blocked = True
            self._block_reason = block_reason
            self._pending = ""
            return StreamEmitEvent(blocked=True, block_reason=block_reason)

        # 2. Check PII across full pending buffer so split secrets are caught before flushing
        sanitized_pending, redacted_now, pii_block = self._apply_pii_policy(self._pending)
        if pii_block:
            self._blocked = True
            self._block_reason = pii_block
            self._pending = ""
            return StreamEmitEvent(blocked=True, block_reason=pii_block)
        self._pending = sanitized_pending

        # 3. Flush safe prefix while keeping a lookbehind holdback tail for next chunk boundary
        if len(self._pending) <= self.holdback_chars:
            return StreamEmitEvent(delta_text="", was_redacted=redacted_now)

        cut = len(self._pending) - self.holdback_chars
        emit_text = self._pending[:cut]
        self._pending = self._pending[cut:]
        self._emitted_full.append(emit_text)
        self._emitted_tail = (self._emitted_tail + emit_text)[-self.overlap_chars :]
        return StreamEmitEvent(delta_text=emit_text, was_redacted=redacted_now)

    def flush(self) -> StreamEmitEvent:
        """Inspect and release any buffered holdback tail when the upstream stream finishes."""
        if self._blocked:
            return StreamEmitEvent(blocked=True, block_reason=self._block_reason)
        if not self._pending:
            return StreamEmitEvent(delta_text="")

        window = (self._emitted_tail + self._pending)[-(self.overlap_chars + len(self._pending)) :]
        block_reason = self._check_block_signals(window)
        if block_reason:
            self._blocked = True
            self._block_reason = block_reason
            self._pending = ""
            return StreamEmitEvent(blocked=True, block_reason=block_reason)

        sanitized_tail, redacted_now, pii_block = self._apply_pii_policy(self._pending)
        if pii_block:
            self._blocked = True
            self._block_reason = pii_block
            self._pending = ""
            return StreamEmitEvent(blocked=True, block_reason=pii_block)

        self._pending = ""
        self._emitted_full.append(sanitized_tail)
        self._emitted_tail = (self._emitted_tail + sanitized_tail)[-self.overlap_chars :]
        return StreamEmitEvent(delta_text=sanitized_tail, was_redacted=redacted_now)

    def build_report(self) -> ScreeningReport:
        """Synthesize a canonical ScreeningReport for telemetry and Redis audit logging."""
        elapsed_ms = round((time.perf_counter() - self._started_at) * 1000.0, 3)
        if self._blocked:
            decision = GuardrailDecision.BLOCK
        elif self._was_redacted:
            decision = GuardrailDecision.REDACT
        else:
            decision = GuardrailDecision.ALLOW

        pii_risk = max((f.confidence for f in self._pii_findings), default=0.0)
        return ScreeningReport(
            decision=decision,
            direction=Direction.OUTPUT,
            template_id=self.template.template_id,
            template_version=self.template.version,
            sanitized_text="" if self._blocked else "".join(self._emitted_full),
            was_redacted=self._was_redacted,
            cache_hit=False,
            latency_ms=elapsed_ms,
            injection_filter=FilterResult(
                match_state=(
                    FilterMatchState.MATCH_FOUND
                    if self._injection_findings
                    else FilterMatchState.NO_MATCH_FOUND
                ),
                risk_score=round(self._max_injection_score, 4),
                findings_count=len(self._injection_findings),
            ),
            pii_filter=FilterResult(
                match_state=(
                    FilterMatchState.MATCH_FOUND
                    if self._pii_findings
                    else FilterMatchState.NO_MATCH_FOUND
                ),
                risk_score=round(pii_risk, 4),
                findings_count=len(self._pii_findings),
            ),
            injection_findings=self._injection_findings,
            pii_findings=self._pii_findings,
            block_reason=self._block_reason,
        )
