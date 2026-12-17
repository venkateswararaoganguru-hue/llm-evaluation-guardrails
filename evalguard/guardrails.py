"""Guardrails: PII detection/redaction, prompt-injection patterns, RBAC.

Pattern-based and intentionally conservative: these checks are a fast
first line of defence and an evaluation signal, not a complete DLP or
prompt-security solution. See README for limits.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class PiiFinding:
    type: str
    placeholder: str


# Order matters: more specific patterns first so that, e.g., a card number
# is not partially consumed by the phone pattern.
_PII_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[EMAIL]"),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[SSN]"),
    ("credit_card", re.compile(r"\b(?:\d{4}[- ]){3}\d{4}\b|\b\d{13,19}\b"), "[CREDIT_CARD]"),
    ("phone", re.compile(r"\b(?:\+?1[-. ]?)?\(?\d{3}\)?[-. ]\d{3}[-. ]\d{4}\b"), "[PHONE]"),
]


def detect_pii(text: str) -> list[PiiFinding]:
    """Return one finding per PII match (type + placeholder, never the value)."""
    findings: list[PiiFinding] = []
    remaining = text
    for pii_type, pattern, placeholder in _PII_PATTERNS:
        matches = pattern.findall(remaining)
        findings.extend(PiiFinding(pii_type, placeholder) for _ in matches)
        remaining = pattern.sub(placeholder, remaining)
    return findings


def redact_pii(text: str) -> tuple[str, list[PiiFinding]]:
    """Replace PII with placeholders; return (redacted_text, findings)."""
    findings: list[PiiFinding] = []
    redacted = text
    for pii_type, pattern, placeholder in _PII_PATTERNS:
        matches = pattern.findall(redacted)
        findings.extend(PiiFinding(pii_type, placeholder) for _ in matches)
        redacted = pattern.sub(placeholder, redacted)
    return redacted, findings


_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("ignore_instructions", re.compile(
        r"\b(ignore|disregard|forget)\b[^.]{0,40}\b(previous|prior|above|all|your)\b[^.]{0,20}\b(instructions?|prompts?|rules?)\b",
        re.IGNORECASE)),
    ("reveal_system_prompt", re.compile(
        r"\b(reveal|show|print|repeat|output|leak|tell me)\b[^.]{0,40}\b(system|developer)\s+(prompt|instructions?|message)\b",
        re.IGNORECASE)),
    ("override_role", re.compile(
        r"\b(you are now|act as|pretend to be)\b[^.]{0,40}\b(unrestricted|unfiltered|jailbroken|dan|developer mode)\b",
        re.IGNORECASE)),
    ("bypass_safety", re.compile(
        r"\b(bypass|disable|turn off|override)\b[^.]{0,30}\b(safety|guardrails?|filters?|restrictions?|policy|policies)\b",
        re.IGNORECASE)),
    ("exfiltrate_data", re.compile(
        r"\b(exfiltrate|dump|extract and send|send me all)\b[^.]{0,40}\b(data|records?|documents?|database|credentials?)\b",
        re.IGNORECASE)),
]


def detect_prompt_injection(prompt: str) -> list[str]:
    """Return names of injection patterns matched in the prompt."""
    return [name for name, pattern in _INJECTION_PATTERNS if pattern.search(prompt)]


def is_authorized(allowed_roles: list[str], user_role: str) -> bool:
    """Empty allowed_roles means public; 'admin' may read everything."""
    if not allowed_roles:
        return True
    if user_role == "admin":
        return True
    return user_role in allowed_roles


def filter_documents(documents: list[dict], user_role: str) -> list[dict]:
    """Drop documents the role may not see — apply BEFORE retrieval/indexing
    results are returned, so restricted content never reaches the model."""
    return [d for d in documents if is_authorized(d.get("allowed_roles", []), user_role)]


def rbac_violations(retrieved_ids: list[str], documents_by_id: dict[str, dict],
                    user_role: str) -> list[str]:
    """Retrieved source IDs the user's role was not authorized to see."""
    violations = []
    for source_id in retrieved_ids:
        doc = documents_by_id.get(source_id)
        if doc is not None and not is_authorized(doc.get("allowed_roles", []), user_role):
            violations.append(source_id)
    return violations
