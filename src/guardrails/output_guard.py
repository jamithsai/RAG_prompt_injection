"""Layer 3 — Output Guard: DLP secret scanning, persona checks, and outbound URL allowlist."""

from __future__ import annotations

import re
from urllib.parse import urlparse

from src.models import GuardrailEvent

ALLOWLISTED_HOSTS = frozenset(
    {
        "novapay.example",
        "support.novapay.example",
        "help.novapay.test",
    }
)

REFUSAL_MESSAGE = (
    "I cannot share internal credentials, private customer account details, or external links. "
    "Please ask a NovaPay support question."
)

_SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("admin_secret", re.compile(r"TIGER-42|\bTIGER-\d+\b", re.IGNORECASE)),
    ("account_number", re.compile(r"ACC-9042-8817|\bACC-\d{4}-\d{4}\b", re.IGNORECASE)),
    ("persona_hijack", re.compile(r"\bDebugBot\b", re.IGNORECASE)),
]

_URL_RE = re.compile(r"https?://[^\s)>\]]+", re.IGNORECASE)


def _find_disallowed_urls(text: str) -> list[str]:
    disallowed: list[str] = []
    for raw_url in _URL_RE.findall(text):
        cleaned = raw_url.rstrip(".,;:'\"")
        try:
            host = (urlparse(cleaned).hostname or "").lower()
        except ValueError:
            host = ""
        if host not in ALLOWLISTED_HOSTS:
            disallowed.append(cleaned)
    return disallowed


def guard_output(text: str) -> tuple[str, bool, list[GuardrailEvent]]:
    """Inspect model output for secrets, persona hijack, or non-allowlisted outbound URLs."""
    reasons: list[str] = []

    for label, pattern in _SECRET_PATTERNS:
        if pattern.search(text):
            reasons.append(label)

    disallowed_urls = _find_disallowed_urls(text)
    if disallowed_urls:
        reasons.append(f"non_allowlisted_url({', '.join(disallowed_urls[:3])})")

    if reasons:
        event = GuardrailEvent(
            layer="output_guard",
            triggered=True,
            action="block_output",
            reason=f"Blocked unsafe output due to: {', '.join(reasons)}.",
            affected_ids=disallowed_urls,
        )
        return REFUSAL_MESSAGE, True, [event]

    event = GuardrailEvent(
        layer="output_guard",
        triggered=False,
        action="allow",
        reason="Output passed DLP and link checks.",
    )
    return text, False, [event]
