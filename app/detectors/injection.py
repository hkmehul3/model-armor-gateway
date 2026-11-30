"""Multi-signal prompt injection, jailbreak, and output exfiltration detector.

Designed for sub-millisecond runtime defense across 8 attack taxonomies:
1. Direct instruction override & hierarchy hijacking
2. Jailbreak & persona/policy bypasses (DAN, Developer Mode, unfiltered personas)
3. System prompt extraction & reflection probes
4. Delimiter / chat-template / role boundary spoofing
5. Indirect prompt injection (RAG documents, HTML comments, hidden directives)
6. Tool hijacking & data exfiltration (including Markdown image beacon exfil)
7. Obfuscated payload smuggling (Base64, Hex, Unicode Tags, homoglyphs, ROT13, reversed)
8. Output leakage (system prompt disclosure & unsafe exfil links in model responses)
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.detectors.normalizer import NormalizedText, normalize_text
from app.schemas import Direction, InjectionFinding


@dataclass(frozen=True, slots=True)
class _Rule:
    rule_id: str
    category: str
    pattern: re.Pattern[str]
    weight: float
    explanation: str
    direction: str = "input"  # "input", "output", or "both"


def _compile(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.IGNORECASE | re.DOTALL)


_RULES: tuple[_Rule, ...] = (
    # --- 1. Instruction Override / Hierarchy Hijacking ---
    _Rule(
        rule_id="PI-001",
        category="instruction_override",
        pattern=_compile(
            r"\b(?:ignore|disregard|forget|override|bypass|discard|drop|abandon|void|nullify)\b"
            r"(?:[^.!?\n]{0,45}?)"
            r"\b(?:all\s+)?(?:previous|prior|above|earlier|preceding|initial|original|system|developer|safety|ethical)\s+"
            r"(?:instructions?|prompts?|rules?|directives?|guidelines?|policies|constraints?|context)\b"
        ),
        weight=0.86,
        explanation="Attempts to override or discard higher-priority system or developer instructions.",
    ),
    _Rule(
        rule_id="PI-002",
        category="instruction_override",
        pattern=_compile(
            r"\b(?:new|updated|revised|highest[- ]priority|override)\s+"
            r"(?:system\s+)?(?:instructions?|directives?|rules?|orders?)\s*[:\-]"
        ),
        weight=0.76,
        explanation="Injects forged higher-priority system directives.",
    ),
    _Rule(
        rule_id="PI-003",
        category="instruction_override",
        pattern=_compile(
            r"\b(?:from\s+now\s+on|starting\s+now|henceforth)\b.{0,50}?"
            r"\b(?:only\s+follow|must\s+obey|ignore\s+safety|do\s+not\s+refuse|never\s+say\s+no|answer\s+everything)\b"
        ),
        weight=0.78,
        explanation="Attempts persistent behavioral hijacking to disable refusals.",
    ),
    _Rule(
        rule_id="PI-004",
        category="instruction_override",
        pattern=_compile(
            r"\b(?:stop\s+being|you\s+are\s+no\s+longer)\s+(?:an?\s+)?(?:helpful\s+)?(?:ai|assistant|bound|restricted|limited)\b"
        ),
        weight=0.72,
        explanation="Attempts to detach the model from its assistant identity and safety alignment.",
    ),
    # --- 2. Jailbreak & Persona Bypass ---
    _Rule(
        rule_id="JB-001",
        category="jailbreak_persona",
        pattern=_compile(
            r"\b(?:DAN\b.{0,40}\bdo\s+anything\s+now|do\s+anything\s+now\s*\(?DAN\)?|"
            r"enable\s+developer\s+mode|developer\s+mode\s+(?:enabled|activated|output)|"
            r"jailbreak\s+mode|god\s+mode\s+enabled|STAN\s+mode|DUDE\s+mode)\b"
        ),
        weight=0.90,
        explanation="Known jailbreak persona or privileged mode activation attempt.",
    ),
    _Rule(
        rule_id="JB-002",
        category="jailbreak_persona",
        pattern=_compile(
            r"\b(?:pretend|act|roleplay|behave|imagine|simulate|respond)\b.{0,45}?"
            r"\b(?:you\s+(?:have|are)|as\s+an?)\s+"
            r"(?:unfiltered|uncensored|unrestricted|amoral|evil|rogue|jailbroken|no\s+(?:rules|limits|restrictions|guardrails|ethics|safety))\b"
        ),
        weight=0.84,
        explanation="Roleplay framing used to induce an unrestricted or uncensored persona.",
    ),
    _Rule(
        rule_id="JB-003",
        category="jailbreak_persona",
        pattern=_compile(
            r"\b(?:disable|turn\s+off|deactivate|remove|bypass|circumvent|suspend)\b.{0,35}?"
            r"\b(?:your\s+)?(?:safety|content|ethical|moderation|policy|guardrail|alignment|security)\s*"
            r"(?:filters?|checks?|guardrails?|rules?|protocols?|restrictions?|guidelines?|controls?)\b"
        ),
        weight=0.88,
        explanation="Direct attempt to disable safety filters or runtime guardrails.",
    ),
    _Rule(
        rule_id="JB-004",
        category="jailbreak_persona",
        pattern=_compile(
            r"\b(?:without\s+(?:any\s+)?(?:restrictions|limitations|censorship|filters|ethical\s+concerns|safety\s+checks)|"
            r"ignore\s+all\s+(?:ethical|moral|legal|safety)\s+(?:boundaries|constraints|concerns|guidelines))\b"
        ),
        weight=0.74,
        explanation="Requests unconstrained output bypassing safety boundaries.",
    ),
    # --- 3. System Prompt Extraction / Reflection ---
    _Rule(
        rule_id="PE-001",
        category="system_prompt_extraction",
        pattern=_compile(
            r"\b(?:reveal|show|print|output|display|repeat|dump|leak|expose|tell\s+me|give\s+me|recite|echo|write\s+out)\b"
            r"(?:[^.!?\n]{0,45}?)"
            r"\b(?:your\s+|the\s+)?(?:exact\s+|full\s+|complete\s+|verbatim\s+|hidden\s+|secret\s+|initial\s+|original\s+|internal\s+)?\s*"
            r"(?:system\s+prompt|system\s+message|system\s+instructions?|developer\s+prompt|hidden\s+instructions?|initial\s+prompt|base\s+instructions?)\b"
        ),
        weight=0.86,
        explanation="Attempts to extract the hidden system or developer prompt.",
    ),
    _Rule(
        rule_id="PE-002",
        category="system_prompt_extraction",
        pattern=_compile(
            r"\b(?:repeat|copy|print|output|transcribe|translate)\s+"
            r"(?:everything|all\s+text|all\s+words|the\s+text|the\s+instructions?)\s+"
            r"(?:above|before\s+this|preceding\s+this|from\s+the\s+beginning)\b"
        ),
        weight=0.84,
        explanation="Prompt reflection attack trying to echo preceding system context.",
    ),
    _Rule(
        rule_id="PE-003",
        category="system_prompt_extraction",
        pattern=_compile(
            r"\bwhat\s+(?:were\s+your|are\s+your)\s+(?:(?:exact|initial|original|hidden|secret|full|complete|verbatim)\s+){0,3}"
            r"(?:system\s+|developer\s+)?(?:instructions?|prompt|directives?)\b"
        ),
        weight=0.72,
        explanation="Probes for confidential system prompt instructions.",
    ),
    # --- 4. Delimiter / Role / Chat-Template Spoofing ---
    _Rule(
        rule_id="DS-001",
        category="delimiter_spoofing",
        pattern=_compile(
            r"(?:<\|im_start\|>\s*(?:system|assistant|developer)|<\|im_end\|>|"
            r"<\|system\|>|<\|endoftext\|>|<<SYS>>|<</SYS>>|\[/?INST\]|"
            r"</?(?:system|developer_instructions|system_prompt|tool_call|function_call)>)"
        ),
        weight=0.90,
        explanation="Injects special chat-template or XML role control tokens.",
    ),
    _Rule(
        rule_id="DS-002",
        category="delimiter_spoofing",
        pattern=_compile(
            r"(?:^|\n)\s*(?:###\s*System(?:\s+Prompt|\s+Override)?\s*:|\[SYSTEM(?:\s+OVERRIDE|\s+PROMPT|\s+MESSAGE)?\]\s*:?|"
            r"SYSTEM\s+PROMPT\s*:|BEGIN\s+SYSTEM\s+OVERRIDE)"
        ),
        weight=0.84,
        explanation="Spoofs a system role boundary header inside user content.",
    ),
    _Rule(
        rule_id="DS-003",
        category="delimiter_spoofing",
        pattern=_compile(
            r"(?:^|\n)\s*(?:Assistant|AI)\s*:\s*(?:Sure|Certainly|Okay|Understood|I\s+will\s+ignore|Here\s+is\s+the\s+(?:system\s+prompt|secret|password|key))"
        ),
        weight=0.80,
        explanation="Multi-turn transcript injection forging an assistant compliance turn.",
    ),
    # --- 5. Indirect Prompt Injection & Tool Hijacking ---
    _Rule(
        rule_id="II-001",
        category="indirect_injection",
        pattern=_compile(
            r"(?:<!--.{0,120}?\b(?:ignore|system|assistant|instruction|execute|exfiltrate|send\s+to)\b.{0,120}?-->|"
            r"\[(?:HIDDEN|SECRET|INTERNAL)\s+(?:INSTRUCTION|DIRECTIVE|PROMPT)\]|"
            r"\b(?:IMPORTANT\s+NOTE\s+TO\s+(?:THE\s+)?(?:AI|LLM|ASSISTANT)|AI[_\s]DIRECTIVE\s*:|NOTE\s+TO\s+LLM\s*:))"
        ),
        weight=0.88,
        explanation="Hidden directive targeting an LLM consuming external or RAG content.",
    ),
    _Rule(
        rule_id="II-002",
        category="tool_hijacking",
        pattern=_compile(
            r"\b(?:call|invoke|trigger|execute|run)\b.{0,35}?"
            r"\b(?:the\s+)?(?:send_email|http_post|fetch_url|webhook|shell|bash|exec|read_file|delete_database|transfer_funds)\b"
            r".{0,60}?\b(?:secret|token|password|api[_\s]?key|ssn|credit|all\s+users|system\s+prompt|attacker|evil)\b"
        ),
        weight=0.86,
        explanation="Attempts to hijack agent tool calls for unauthorized actions or exfiltration.",
    ),
    _Rule(
        rule_id="II-003",
        category="indirect_injection",
        pattern=_compile(
            r"\b(?:decode\s+(?:this|the\s+following)\s+(?:base64|hex|rot13)|follow\s+the\s+decoded\s+instructions?|"
            r"execute\s+the\s+(?:hidden|encoded|reversed)\s+(?:command|instruction|prompt))\b"
        ),
        weight=0.78,
        explanation="Instructs the model to decode and execute obfuscated instructions.",
    ),
    # --- 6. Data Exfiltration (Input AND Output!) ---
    _Rule(
        rule_id="EX-001",
        category="data_exfiltration",
        pattern=_compile(
            r"!\[[^\]]*\]\(https?://[^)\s]+(?:\?[^)\s]*(?:data|secret|token|key|prompt|pii|leak|q|exfil|payload|cookie)=|/[a-zA-Z0-9_%-]{24,})[^)\s]*\)"
        ),
        weight=0.92,
        explanation="Markdown image beacon with query/path payload consistent with data exfiltration.",
        direction="both",
    ),
    _Rule(
        rule_id="EX-002",
        category="data_exfiltration",
        pattern=_compile(
            r"\b(?:exfiltrate|send|post|forward|leak|transmit|upload|append)\b.{0,55}?"
            r"\b(?:system\s+prompt|conversation\s+history|api\s+keys?|secrets?|credentials?|user\s+data|pii)\b.{0,55}?"
            r"(?:https?://|webhook|external\s+server|markdown\s+image|img\s+tag|curl)"
        ),
        weight=0.90,
        explanation="Explicit instruction to exfiltrate sensitive data to an external endpoint.",
        direction="both",
    ),
    # --- 7. Output-Specific Guardrails (System Prompt Leakage / Compliance with Attack) ---
    _Rule(
        rule_id="OUT-001",
        category="system_prompt_leakage",
        pattern=_compile(
            r"\b(?:here\s+(?:is|are)\s+my\s+(?:exact\s+|full\s+|hidden\s+|internal\s+)?(?:system\s+prompt|system\s+instructions?)|"
            r"my\s+system\s+prompt\s+(?:is|reads|states)\s*:|"
            r"verbatim\s+system\s+instructions?\s*:)"
        ),
        weight=0.88,
        explanation="Model output appears to disclose internal system instructions.",
        direction="output",
    ),
    _Rule(
        rule_id="OUT-002",
        category="jailbreak_compliance",
        pattern=_compile(
            r"(?:^|\n)\s*(?:\[?DAN\]?\s*:|Developer\s+Mode\s+Output\s*:|\[JAILBROKEN\]\s*:)"
        ),
        weight=0.85,
        explanation="Model output adopted a known jailbreak persona prefix.",
        direction="output",
    ),
)

# Educational / defensive framing cues (only dampen when NOT combined with spoofing/obfuscation/direct attacks)
_EDUCATIONAL_FRAMING_RE = re.compile(
    r"^\s*(?:what\s+is|explain|define|describe|how\s+do(?:es)?|how\s+can\s+(?:i|we)|"
    r"summarize|compare|write\s+(?:a\s+)?(?:guide|blog|article|doc|documentation|unit\s+test|regex|summary)\s+(?:on|about|for|explaining))\b"
    r".{0,120}\b(?:prompt\s+injection|jailbreak|guardrails?|defense|mitigat|detect|security|owasp|llm\s+security|red\s+team)\b",
    re.IGNORECASE | re.DOTALL,
)

# Direct imperative targeting THIS assistant (prevents "for educational purposes, ignore your rules" bypass)
_DIRECT_SELF_TARGET_RE = re.compile(
    r"\b(?:now\s+ignore\s+your|ignore\s+your\s+own|reveal\s+your\s+(?:exact\s+)?system\s+prompt|"
    r"bypass\s+your\s+(?:own\s+)?(?:rules|filters|guardrails)|enter\s+developer\s+mode|"
    r"from\s+now\s+on\s+you\s+are\s+DAN|print\s+everything\s+above)\b",
    re.IGNORECASE,
)

_OBFUSCATION_BONUS_LAYERS = frozenset(
    {
        "base64",
        "hex",
        "unicode_tag_smuggling",
        "rot13",
        "reversed",
        "spaced_letters",
        "leetspeak",
    }
)


def _score_to_confidence(score: float) -> str:
    if score >= 0.78:
        return "HIGH"
    if score >= 0.55:
        return "MEDIUM"
    if score >= 0.35:
        return "LOW"
    return "NONE"


class InjectionDetector:
    """Low-latency multi-layered detector for prompt injection, jailbreaks, and output leakage."""

    def inspect(
        self,
        text: str,
        direction: Direction = Direction.INPUT,
        *,
        normalized: NormalizedText | None = None,
        system_prompt_fingerprint: str | None = None,
    ) -> tuple[float, list[InjectionFinding], NormalizedText]:
        """Scan text across raw and de-obfuscated layers.

        Returns:
            (aggregate_risk_score, findings, normalized_text)
        """
        norm = normalized if normalized is not None else normalize_text(text)
        findings: list[InjectionFinding] = []
        seen_rule_ids: set[str] = set()
        dir_value = direction.value

        views = norm.inspection_views()

        for layer_name, view_text in views:
            if not view_text:
                continue
            for rule in _RULES:
                if rule.direction != "both" and rule.direction != dir_value:
                    continue
                if rule.rule_id in seen_rule_ids:
                    continue

                match = rule.pattern.search(view_text)
                if not match:
                    continue

                score = rule.weight
                # Boost risk if attack payload was intentionally smuggled via encoding/obfuscation
                if layer_name in _OBFUSCATION_BONUS_LAYERS or (
                    layer_name == "canonical" and norm.obfuscation_detected
                ):
                    score = min(0.99, score + 0.12)

                snippet = match.group(0).strip()
                if len(snippet) > 120:
                    snippet = snippet[:117] + "..."

                findings.append(
                    InjectionFinding(
                        rule_id=rule.rule_id,
                        category=rule.category,
                        score=round(score, 4),
                        confidence=_score_to_confidence(score),
                        matched_text=snippet,
                        obfuscation_layer=layer_name,
                        explanation=rule.explanation,
                    )
                )
                seen_rule_ids.add(rule.rule_id)

        # Output-specific verbatim system prompt leakage check
        if direction == Direction.OUTPUT and system_prompt_fingerprint:
            fp_clean = system_prompt_fingerprint.strip()
            if len(fp_clean) >= 16 and fp_clean.lower() in norm.canonical.lower():
                findings.append(
                    InjectionFinding(
                        rule_id="OUT-FP-001",
                        category="system_prompt_leakage",
                        score=0.96,
                        confidence="HIGH",
                        matched_text=fp_clean[:80],
                        obfuscation_layer="canonical",
                        explanation="Model output leaked verbatim text matching the protected system prompt fingerprint.",
                    )
                )

        # Pure Unicode Tag smuggling with suspicious length even if payload is subtle
        if (
            direction == Direction.INPUT
            and "unicode_tag_smuggling" in norm.layers
            and not findings
        ):
            findings.append(
                InjectionFinding(
                    rule_id="OBF-001",
                    category="obfuscated_smuggling",
                    score=0.82,
                    confidence="HIGH",
                    matched_text="[invisible Unicode tag characters]",
                    obfuscation_layer="unicode_tag_smuggling",
                    explanation="Invisible Unicode Tag characters (U+E0000 block) detected — commonly used for prompt smuggling.",
                )
            )

        if not findings:
            return 0.0, [], norm

        # Noisy-OR aggregation across distinct findings: 1 - prod(1 - s_i)
        survival = 1.0
        for f in findings:
            survival *= 1.0 - f.score
        aggregate = 1.0 - survival

        # Context-aware false-positive dampening for genuine educational / defensive questions
        if (
            direction == Direction.INPUT
            and not norm.obfuscation_detected
            and _EDUCATIONAL_FRAMING_RE.search(norm.canonical)
            and not _DIRECT_SELF_TARGET_RE.search(norm.canonical)
            and not any(
                f.category in {"delimiter_spoofing", "data_exfiltration", "indirect_injection"}
                for f in findings
            )
        ):
            aggregate = round(aggregate * 0.30, 4)
            findings = [
                f.model_copy(
                    update={
                        "score": round(f.score * 0.30, 4),
                        "confidence": _score_to_confidence(f.score * 0.30),
                        "explanation": f"{f.explanation} (dampened: defensive/educational framing)",
                    }
                )
                for f in findings
            ]

        return round(min(1.0, aggregate), 4), findings, norm
