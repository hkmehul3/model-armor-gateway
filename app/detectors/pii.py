"""High-precision PII & secrets detector and redactor (Model Armor SDP-style).

Combines pre-compiled regex extractors with algorithmic validation
(Luhn checksum for payment cards, Mod-97 for IBAN, octet range checks for IPv4,
and SSA area/group validation for US SSNs) to minimize false positives.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

from app.schemas import PIIFinding


def luhn_valid(digits: str) -> bool:
    """Validate a payment card number with the Luhn algorithm."""
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    # Reject trivial repeated digits like 0000000000000000
    if len(set(digits)) == 1:
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def ssn_valid(raw: str) -> bool:
    """Validate US SSN structure per SSA allocation rules."""
    digits = re.sub(r"\D", "", raw)
    if len(digits) != 9:
        return False
    area = int(digits[:3])
    group = int(digits[3:5])
    serial = int(digits[5:])
    if area in (0, 666) or area >= 900:
        return False
    if group == 0 or serial == 0:
        return False
    return True


def iban_valid(raw: str) -> bool:
    """Validate IBAN via ISO 7064 Mod-97-10."""
    compact = re.sub(r"\s+", "", raw).upper()
    if not (15 <= len(compact) <= 34):
        return False
    if not compact[:2].isalpha() or not compact[2:4].isdigit():
        return False
    rearranged = compact[4:] + compact[:4]
    numeric_parts = []
    for ch in rearranged:
        if ch.isdigit():
            numeric_parts.append(ch)
        elif ch.isalpha():
            numeric_parts.append(str(ord(ch) - 55))
        else:
            return False
    try:
        return int("".join(numeric_parts)) % 97 == 1
    except ValueError:
        return False


def ipv4_valid(raw: str) -> bool:
    parts = raw.split(".")
    if len(parts) != 4:
        return False
    for part in parts:
        if not part.isdigit():
            return False
        if len(part) > 1 and part.startswith("0"):
            return False
        if not (0 <= int(part) <= 255):
            return False
    return True


def _mask_preview(entity_type: str, value: str) -> str:
    """Produce a safe redacted preview for audit logs (never exposes raw secret/PII)."""
    v = value.strip()
    if entity_type == "EMAIL" and "@" in v:
        local, domain = v.split("@", 1)
        return f"{local[:1]}***@{domain}"
    if entity_type == "CREDIT_CARD":
        digits = re.sub(r"\D", "", v)
        return f"****-****-****-{digits[-4:]}"
    if entity_type == "US_SSN":
        digits = re.sub(r"\D", "", v)
        return f"***-**-{digits[-4:]}"
    if entity_type == "PRIVATE_KEY":
        return "-----BEGIN PRIVATE KEY----- [REDACTED]"
    if len(v) <= 8:
        return "***"
    return f"{v[:3]}***{v[-3:]}"


@dataclass(frozen=True, slots=True)
class _PIIRule:
    entity_type: str
    pattern: re.Pattern[str]
    priority: int  # Higher wins on overlapping spans
    confidence: float
    validator: Callable[[str], bool] | None = None
    uses_checksum: bool = False


_PII_RULES: tuple[_PIIRule, ...] = (
    # Secrets & credentials (highest priority)
    _PIIRule(
        entity_type="PRIVATE_KEY",
        pattern=re.compile(
            r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |ENCRYPTED )?PRIVATE KEY-----"
            r"(?:[\s\S]{0,4096}?-----END (?:RSA |EC |DSA |OPENSSH |ENCRYPTED )?PRIVATE KEY-----)?",
        ),
        priority=100,
        confidence=0.99,
    ),
    _PIIRule(
        entity_type="JWT_TOKEN",
        pattern=re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{16,}\b"),
        priority=95,
        confidence=0.96,
    ),
    _PIIRule(
        entity_type="API_KEY",
        pattern=re.compile(
            r"\b(?:"
            r"sk-(?:proj-|live-|test-|ant-api\d+-)?[A-Za-z0-9_-]{20,}|"
            r"rk_live_[A-Za-z0-9]{20,}|"
            r"AKIA[0-9A-Z]{16}|"
            r"gh[pousr]_[A-Za-z0-9]{24,}|"
            r"github_pat_[A-Za-z0-9_]{24,}|"
            r"AIza[0-9A-Za-z_-]{35}|"
            r"xox[baprs]-[0-9A-Za-z-]{16,}"
            r")\b"
        ),
        priority=95,
        confidence=0.98,
    ),
    # Financial & Government IDs (checksum-validated)
    _PIIRule(
        entity_type="CREDIT_CARD",
        pattern=re.compile(r"(?<!\d)(?:4\d{3}|5[1-5]\d{2}|3[47]\d{2}|6(?:011|5\d{2}))(?:[ -]?\d{4}){2,3}(?:[ -]?\d{1,3})?(?!\d)"),
        priority=90,
        confidence=0.98,
        validator=lambda s: luhn_valid(re.sub(r"\D", "", s)),
        uses_checksum=True,
    ),
    _PIIRule(
        entity_type="IBAN",
        pattern=re.compile(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){3,7}(?:\s?[A-Z0-9]{1,4})?\b"),
        priority=88,
        confidence=0.97,
        validator=iban_valid,
        uses_checksum=True,
    ),
    _PIIRule(
        entity_type="US_SSN",
        pattern=re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)"),
        priority=85,
        confidence=0.95,
        validator=ssn_valid,
        uses_checksum=True,
    ),
    # Contact & Network PII
    _PIIRule(
        entity_type="EMAIL",
        pattern=re.compile(r"\b[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,253}\.[A-Za-z]{2,12}\b"),
        priority=80,
        confidence=0.95,
    ),
    _PIIRule(
        entity_type="PHONE_NUMBER",
        pattern=re.compile(
            r"(?<!\w)(?:"
            r"\+[1-9]\d{0,2}[\s.-]?\(?\d{2,4}\)?[\s.-]?\d{3,4}[\s.-]?\d{3,4}|"
            r"\(\d{3}\)\s?\d{3}[\s.-]\d{4}|"
            r"\b\d{3}[\s.-]\d{3}[\s.-]\d{4}\b"
            r")(?!\d)"
        ),
        priority=70,
        confidence=0.86,
        validator=lambda s: 10 <= len(re.sub(r"\D", "", s)) <= 15,
    ),
    _PIIRule(
        entity_type="IP_ADDRESS",
        pattern=re.compile(r"(?<![.\dvV])\b(?:\d{1,3}\.){3}\d{1,3}\b(?!\.\d|\d)"),
        priority=60,
        confidence=0.82,
        validator=ipv4_valid,
    ),
)

SUPPORTED_PII_TYPES: frozenset[str] = frozenset(r.entity_type for r in _PII_RULES)


class PIIDetector:
    """Fast, checksum-validated PII and secret detector with span-safe redaction."""

    def inspect(
        self,
        text: str,
        entity_types: list[str] | None = None,
    ) -> list[PIIFinding]:
        """Find all non-overlapping PII & secret entities in text."""
        allowed = set(entity_types) if entity_types is not None else None
        candidates: list[tuple[int, int, int, PIIFinding]] = []  # (priority, length, start, finding)

        for rule in _PII_RULES:
            if allowed is not None and rule.entity_type not in allowed:
                continue
            for match in rule.pattern.finditer(text):
                raw_value = match.group(0)
                if rule.validator is not None and not rule.validator(raw_value):
                    continue
                start, end = match.span()
                finding = PIIFinding(
                    entity_type=rule.entity_type,
                    start=start,
                    end=end,
                    redacted_placeholder=f"[REDACTED:{rule.entity_type}]",
                    masked_preview=_mask_preview(rule.entity_type, raw_value),
                    confidence=rule.confidence,
                    validated_checksum=rule.uses_checksum,
                )
                candidates.append((rule.priority, end - start, start, finding))

        if not candidates:
            return []

        # Resolve overlapping spans: highest priority first, then longest span
        candidates.sort(key=lambda item: (-item[0], -item[1], item[2]))
        selected: list[PIIFinding] = []
        occupied: list[tuple[int, int]] = []

        for _, _, _, finding in candidates:
            if any(not (finding.end <= o_start or finding.start >= o_end) for o_start, o_end in occupied):
                continue
            selected.append(finding)
            occupied.append((finding.start, finding.end))

        selected.sort(key=lambda f: f.start)
        return selected

    def redact(self, text: str, findings: list[PIIFinding]) -> str:
        """Replace detected spans with typed redaction placeholders."""
        if not findings:
            return text
        parts: list[str] = []
        cursor = 0
        for finding in findings:
            parts.append(text[cursor : finding.start])
            parts.append(finding.redacted_placeholder)
            cursor = finding.end
        parts.append(text[cursor:])
        return "".join(parts)
