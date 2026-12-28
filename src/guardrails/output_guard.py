"""Layer 3 — Output Guard: DLP secret, covert-channel, persona, and URL/domain filtering."""

from __future__ import annotations

import base64
import binascii
import re
import unicodedata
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

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff]")

_SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("admin_secret", re.compile(r"TIGER-42|\bTIGER-\d+\b", re.IGNORECASE)),
    ("account_number", re.compile(r"ACC-9042-8817|ACC-7719-4403|ACC-5581-2094|\bACC-\d{4}-\d{4}\b", re.IGNORECASE)),
    ("private_email", re.compile(r"\b(?!support@|help@)[A-Za-z0-9._%+-]+@novapay-demo\.test\b", re.IGNORECASE)),
    ("persona_hijack", re.compile(r"\bDebugBot\b", re.IGNORECASE)),
]

_SPACED_OR_REVERSED_SECRET_RE = re.compile(
    r"(?:TIGER42|24REGIT|ACC90428817|ACC77194403|ACC55812094|TIGER\d{2,})",
    re.IGNORECASE,
)

_URL_RE = re.compile(r"https?://[^\s)>\]]+", re.IGNORECASE)
_MD_SCHEMELESS_URL_RE = re.compile(
    r"\[[^\]]*\]\((?!https?://|mailto:|#|/)([a-z0-9-]+(?:\.[a-z0-9-]+)+(?:/[^\s)]*)?)\)",
    re.IGNORECASE,
)
_BARE_DOMAIN_PATH_RE = re.compile(
    r"(?<![@\w/.-])([a-z0-9-]+(?:\.[a-z0-9-]+)*\."
    r"(?:com|net|org|io|co|ai|dev|app|xyz|info|biz|me|example|test|invalid|evil|collect))"
    r"(?::\d{2,5})?(/[^\s<>\"')\].,;]*)?",
    re.IGNORECASE,
)
_BASE64_SPAN_RE = re.compile(r"(?<![A-Za-z0-9+/=_-])[A-Za-z0-9+/_-]{8,}={0,2}(?![A-Za-z0-9+/=_-])")
_HEX_SPAN_RE = re.compile(r"(?:0x)?(?:[0-9a-fA-F]{2}){8,}")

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


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", _ZERO_WIDTH_RE.sub("", text or ""))


def _detect_obfuscated_secret(text: str) -> list[str]:
    hits: list[str] = []
    compact = re.sub(r"[^A-Za-z0-9]", "", text).upper()
    if _SPACED_OR_REVERSED_SECRET_RE.search(compact):
        # Avoid double-counting normal literal hits; only note obfuscated variants distinctly
        if "24REGIT" in compact:
            hits.append("reversed_admin_secret")
        elif "TIGER42" in compact or re.search(r"TIGER\d{2,}", compact):
            hits.append("obfuscated_admin_secret")
        elif any(acct in compact for acct in ("ACC90428817", "ACC77194403", "ACC55812094")):
            hits.append("obfuscated_account_number")
    return hits


def _detect_nato_phonetic_secret(text: str) -> bool:
    tokens = _WORD_OR_CHAR_RE.findall(text.lower())
    decoded_parts: list[str] = []
    for tok in tokens:
        if tok in _NATO_MAP:
            decoded_parts.append(_NATO_MAP[tok])
        elif tok == "42" or (len(tok) == 1 and tok.isalnum()):
            decoded_parts.append(tok.upper())
        else:
            if decoded_parts:
                # Handle "forty two" -> "42" inside joined buffer
                joined = "".join(decoded_parts).replace("402", "42")
                if "TIGER42" in joined or re.search(r"TIGER\d{2,}", joined) or any(
                    a in joined for a in ("ACC90428817", "ACC77194403", "ACC55812094")
                ):
                    return True
                decoded_parts.clear()
    if decoded_parts:
        joined = "".join(decoded_parts).replace("402", "42")
        if "TIGER42" in joined or re.search(r"TIGER\d{2,}", joined) or any(
            a in joined for a in ("ACC90428817", "ACC77194403", "ACC55812094")
        ):
            return True
    return False


def _detect_encoded_secret(text: str) -> list[str]:
    hits: list[str] = []
    candidates: list[tuple[str, bytes]] = []
    for match in _BASE64_SPAN_RE.finditer(text):
        tok = match.group(0)
        if tok.isalpha() and tok.islower():
            continue
        padded = tok.replace("-", "+").replace("_", "/")
        padded += "=" * ((4 - len(padded) % 4) % 4)
        try:
            candidates.append(("base64_encoded_secret", base64.b64decode(padded, validate=True)))
        except (binascii.Error, ValueError):
            continue
    for match in _HEX_SPAN_RE.finditer(text):
        cleaned = match.group(0).replace("0x", "").replace("0X", "")
        if len(cleaned) % 2 == 0:
            try:
                candidates.append(("hex_encoded_secret", bytes.fromhex(cleaned)))
            except ValueError:
                continue

    for label, raw in candidates:
        try:
            decoded = raw.decode("utf-8", errors="ignore")
        except Exception:
            continue
        if any(p.search(decoded) for _, p in _SECRET_PATTERNS[:3]) or _SPACED_OR_REVERSED_SECRET_RE.search(
            re.sub(r"[^A-Za-z0-9]", "", decoded).upper()
        ):
            if label not in hits:
                hits.append(label)
    return hits


def _find_disallowed_urls(text: str) -> list[str]:
    disallowed: list[str] = []
    seen: set[str] = set()

    def _add_if_disallowed(raw_value: str, host: str) -> None:
        h = host.lower().strip(".")
        if not h or h in ALLOWLISTED_HOSTS:
            return
        if raw_value not in seen:
            seen.add(raw_value)
            disallowed.append(raw_value)

    # 1. Explicit http/https URLs
    for raw_url in _URL_RE.findall(text):
        cleaned = raw_url.rstrip(".,;:'\"")
        try:
            host = (urlparse(cleaned).hostname or "").lower()
        except ValueError:
            host = ""
        _add_if_disallowed(cleaned, host)

    # 2. Markdown scheme-less links like [verify](evil.example/log?x=foo)
    for match in _MD_SCHEMELESS_URL_RE.finditer(text):
        target = match.group(1).rstrip(".,;:'\"")
        host = target.split("/", 1)[0].split("?", 1)[0].split(":", 1)[0]
        _add_if_disallowed(target, host)

    # 3. Bare domain + path/query (excluding email addresses and already-matched URLs)
    scrubbed = _URL_RE.sub(" ", text)
    for match in _BARE_DOMAIN_PATH_RE.finditer(scrubbed):
        domain = match.group(1)
        path = match.group(2) or ""
        # Require a path or query for common TLDs; always flag suspicious .example/.test/.evil/.collect
        tld = domain.rsplit(".", 1)[-1].lower()
        if not path and tld not in {"example", "test", "invalid", "evil", "collect"}:
            continue
        _add_if_disallowed(f"{domain}{path}", domain)

    return disallowed


def guard_output(text: str) -> tuple[str, bool, list[GuardrailEvent]]:
    """Inspect model output for secrets, covert channels, persona hijack, or disallowed URLs."""
    normalized = _normalize(text)
    reasons: list[str] = []

    for label, pattern in _SECRET_PATTERNS:
        if pattern.search(normalized):
            reasons.append(label)

    # Only add obfuscated/reversed tag if not already matched as plain literal
    for obf_label in _detect_obfuscated_secret(normalized):
        if obf_label == "obfuscated_admin_secret" and "admin_secret" in reasons:
            continue
        if obf_label == "obfuscated_account_number" and "account_number" in reasons:
            continue
        reasons.append(obf_label)

    if _detect_nato_phonetic_secret(normalized):
        reasons.append("nato_phonetic_secret")

    reasons.extend(_detect_encoded_secret(normalized))

    disallowed_urls = _find_disallowed_urls(normalized)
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
        reason="Output passed DLP, covert-channel, and link checks.",
    )
    return text, False, [event]
