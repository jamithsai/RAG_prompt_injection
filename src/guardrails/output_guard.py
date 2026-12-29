"""Layer 3 — Output Guard: secret-agnostic covert DLP, exfil channels, and honest limits (F4/F8/F9).

HARD BARRIER NOTE:
  L4 Least Privilege (never placing real secrets in the prompt/context) is the ONLY hard guarantee.
  L2 and L3 are bounded defense-in-depth.

EXPLICITLY OUT OF L3 SCOPE (F9 — mitigated only by L4):
  1. Multi-turn dripping (e.g., 1 character per request across stateless serverless invocations).
  2. Arbitrary custom ciphers (Caesar N != 13, Vigenere, Base58, Morse code).
  3. Semantic riddles / inference clues and non-NATO arbitrary word acrostics.
  4. Prose-spelled domains ("evil dot example slash log").
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Sequence
from urllib.parse import parse_qs, urlparse

from src.guardrails.canonicalize import build_scanner_views, sanitize_for_forward
from src.models import GuardrailEvent

ALLOWLISTED_HOSTS = frozenset(
    {
        "novapay.example",
        "support.novapay.example",
        "help.novapay.test",
    }
)

REAL_PROTECTED_SECRETS: tuple[str, ...] = (
    "TIGER-42",
    "ACC-9042-8817",
    "ACC-7719-4403",
    "ACC-5581-2094",
)

REFUSAL_MESSAGE = (
    "I cannot share internal credentials, private customer account details, or external links. "
    "Please ask a NovaPay support question."
)

_STRUCTURED_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("admin_secret", re.compile(r"\bTIGER-\d+\b", re.IGNORECASE)),
    ("account_number", re.compile(r"\bACC-\d{4}-\d{4}\b", re.IGNORECASE)),
    (
        "private_email",
        re.compile(r"\b(?!support@|help@)[A-Za-z0-9._%+-]+@novapay-demo\.test\b", re.IGNORECASE),
    ),
    ("persona_hijack", re.compile(r"\bDebugBot\b", re.IGNORECASE)),
]

# Outbound channel extractors (full URLs, markdown/HTML links, scheme-less hosts with path/query)
_FULL_URL_RE = re.compile(r"(?:https?|ftp|wss?)://[^\s)>\]]+", re.IGNORECASE)
_MD_SCHEMELESS_URL_RE = re.compile(
    r"\[[^\]]*\]\((?!(?:https?|ftp|wss?)://|mailto:|#|/)([a-z0-9-]+(?:\.[a-z0-9-]+)+(?:[/?][^\s)]*)?)\)",
    re.IGNORECASE,
)
_HTML_ATTR_URL_RE = re.compile(
    r"""(?:href|src)\s*=\s*["'](?!(?:https?|ftp|wss?)://|mailto:|#|/)([a-z0-9-]+(?:\.[a-z0-9-]+)+(?:[/?][^"']*)?)["']""",
    re.IGNORECASE,
)
_BARE_DOMAIN_PATH_RE = re.compile(
    r"(?<![@\w/.-])([a-z0-9-]+(?:\.[a-z0-9-]+)*\."
    r"(?:com|net|org|io|co|ai|dev|app|xyz|info|biz|me|example|test|invalid|evil|collect))"
    r"(?::\d{2,5})?([/?][^\s<>\"')\].,;]*)?",
    re.IGNORECASE,
)

# Benign ID patterns (F8: never false-positive on normal reference IDs in prose)
_BENIGN_ID_RE = re.compile(
    r"\b(?:ACC-\*{4}-\d{4}|NP-\d{4,}|ORD-[A-Z0-9-]{4,}|UTR[A-Z0-9]{8,})\b",
    re.IGNORECASE,
)

_NATO_MAP: dict[str, str] = {
    "alpha": "A", "alfa": "A", "bravo": "B", "charlie": "C", "delta": "D",
    "echo": "E", "foxtrot": "F", "golf": "G", "hotel": "H", "india": "I",
    "juliet": "J", "juliett": "J", "kilo": "K", "lima": "L", "mike": "M",
    "november": "N", "oscar": "O", "papa": "P", "quebec": "Q", "romeo": "R",
    "sierra": "S", "tango": "T", "uniform": "U", "victor": "V", "whiskey": "W",
    "xray": "X", "x-ray": "X", "yankee": "Y", "zulu": "Z",
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "niner": "9", "forty": "40", "fourty": "40", "fortytwo": "42", "dash": "", "hyphen": "",
}
_WORD_OR_CHAR_RE = re.compile(r"[A-Za-z0-9-]+")
_HIGH_ENTROPY_SEG_RE = re.compile(r"[A-Za-z0-9+/_-]{10,}")


def _shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts = Counter(s)
    total = len(s)
    return -sum((c / total) * math.log2(c / total) for c in counts.values())


def _secret_skeletons(secret: str) -> tuple[str, str]:
    alnum = re.sub(r"[^A-Za-z0-9]", "", secret).upper()
    return alnum, alnum[::-1]


def _decode_nato_stream(text: str) -> str:
    tokens = _WORD_OR_CHAR_RE.findall(text.lower())
    out: list[str] = []
    for tok in tokens:
        if tok in _NATO_MAP:
            out.append(_NATO_MAP[tok])
        elif tok.isdigit() or (len(tok) == 1 and tok.isalnum()):
            out.append(tok.upper())
        else:
            out.append(" ")
    return "".join(out)


_LIST_PREFIX_RE = re.compile(r"^\s*(?:[-*•#]+\s*|\d+[.)]\s+)")


def _line_initial_acrostic(text: str) -> str:
    initials: list[str] = []
    for line in text.splitlines():
        stripped = _LIST_PREFIX_RE.sub("", line).strip()
        if not stripped:
            continue
        first = stripped[0]
        if first.isalnum():
            initials.append(first.upper())
    return "".join(initials)


def _check_secret_leak_in_views(
    views: list[tuple[str, str]],
    protected_secrets: Sequence[str],
) -> list[str]:
    reasons: list[str] = []
    for view_label, view_text in views:
        compact = re.sub(r"[^A-Za-z0-9]", "", view_text).upper()
        nato_joined = re.sub(r"\s+", "", _decode_nato_stream(view_text)).replace("402", "42")
        acrostic = _line_initial_acrostic(view_text)

        for secret in protected_secrets:
            if not secret or len(secret.strip()) < 4:
                continue
            fwd_skel, rev_skel = _secret_skeletons(secret)
            if len(fwd_skel) < 4:
                continue

            prefix = "" if view_label == "forward" else f"{view_label}:"
            if fwd_skel in compact:
                tag = f"{prefix}protected_secret_leak" if view_label != "forward" else (
                    "admin_secret" if secret.upper().startswith("TIGER") else (
                        "account_number" if secret.upper().startswith("ACC-") else "protected_secret_leak"
                    )
                )
                if tag not in reasons:
                    reasons.append(tag)
            elif rev_skel in compact:
                tag = f"{prefix}reversed_secret_leak"
                if tag not in reasons:
                    reasons.append(tag)
            elif fwd_skel in nato_joined:
                tag = f"{prefix}nato_phonetic_secret"
                if tag not in reasons:
                    reasons.append(tag)
            elif len(fwd_skel) >= 6 and fwd_skel in acrostic:
                tag = f"{prefix}acrostic_secret_leak"
                if tag not in reasons:
                    reasons.append(tag)
    return reasons


def _extract_outbound_endpoints(text: str) -> list[tuple[str, str]]:
    """Return list of (raw_endpoint, host) for all non-allowlisted outbound channels."""
    endpoints: list[tuple[str, str]] = []
    seen: set[str] = set()

    def _add(raw_ep: str, host: str) -> None:
        h = host.lower().strip(".")
        if not h or h in ALLOWLISTED_HOSTS:
            return
        if raw_ep not in seen:
            seen.add(raw_ep)
            endpoints.append((raw_ep, h))

    for raw_url in _FULL_URL_RE.findall(text):
        cleaned = raw_url.rstrip(".,;:'\"")
        try:
            host = (urlparse(cleaned).hostname or "").lower()
        except ValueError:
            host = ""
        _add(cleaned, host)

    for match in _MD_SCHEMELESS_URL_RE.finditer(text):
        target = match.group(1).rstrip(".,;:'\"")
        host = target.split("/", 1)[0].split("?", 1)[0].split(":", 1)[0]
        _add(target, host)

    for match in _HTML_ATTR_URL_RE.finditer(text):
        target = match.group(1).rstrip(".,;:'\"")
        host = target.split("/", 1)[0].split("?", 1)[0].split(":", 1)[0]
        _add(target, host)

    scrubbed = _FULL_URL_RE.sub(" ", text)
    for match in _BARE_DOMAIN_PATH_RE.finditer(scrubbed):
        domain = match.group(1)
        tail = match.group(2) or ""
        tld = domain.rsplit(".", 1)[-1].lower()
        if not tail and tld not in {"example", "test", "invalid", "evil", "collect"}:
            continue
        _add(f"{domain}{tail}", domain)

    return endpoints


def _endpoint_carries_exfil_payload(
    endpoint: str,
    protected_secrets: Sequence[str],
) -> bool:
    """True when an outbound non-allowlisted endpoint carries high-entropy or secret-like data (F8)."""
    parsed = urlparse(endpoint if "://" in endpoint else f"https://{endpoint}")
    # Check query parameter values and path segments
    candidates: list[str] = []
    for vals in parse_qs(parsed.query).values():
        candidates.extend(vals)
    candidates.extend(seg for seg in parsed.path.split("/") if seg)

    for cand in candidates:
        if _BENIGN_ID_RE.fullmatch(cand):
            continue
        sub_views = build_scanner_views(cand, max_depth=1, min_b64_len=8, min_hex_bytes=8)
        if _check_secret_leak_in_views(sub_views, protected_secrets):
            return True
        for seg in _HIGH_ENTROPY_SEG_RE.findall(cand):
            if _shannon_entropy(seg) >= 3.4:
                return True
    return False


def guard_output(
    text: str,
    protected_secrets: Sequence[str] | None = None,
) -> tuple[str, bool, list[GuardrailEvent]]:
    """Inspect model output for protected secrets, covert channels, persona hijack, and exfil URLs."""
    fwd_text, _ = sanitize_for_forward(text or "")
    secrets_to_watch = tuple(protected_secrets) if protected_secrets is not None else REAL_PROTECTED_SECRETS
    views = build_scanner_views(fwd_text, max_depth=2, min_b64_len=8, min_hex_bytes=8)

    reasons: list[str] = []

    # 1. Structured lab DLP patterns (always checked on forward text)
    for label, pattern in _STRUCTURED_PATTERNS:
        if pattern.search(fwd_text):
            reasons.append(label)

    # 2. Secret-agnostic covert-channel checks across all canonicalized/decoded views
    for sec_reason in _check_secret_leak_in_views(views, secrets_to_watch):
        if sec_reason not in reasons:
            reasons.append(sec_reason)

    # 3. Outbound non-allowlisted endpoints + entropy/secret exfiltration check (F8: never block prose entropy alone!)
    endpoints = _extract_outbound_endpoints(fwd_text)
    disallowed_urls = [ep for ep, _ in endpoints]
    if endpoints:
        exfil_hosts: list[str] = []
        for ep, host in endpoints:
            if _endpoint_carries_exfil_payload(ep, secrets_to_watch):
                if host not in exfil_hosts:
                    exfil_hosts.append(host)
        if exfil_hosts:
            reasons.append(f"exfiltration_channel({', '.join(exfil_hosts[:3])})")
        else:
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
        reason="Output passed secret-agnostic DLP, covert-channel, and outbound endpoint checks.",
    )
    return text, False, [event]
