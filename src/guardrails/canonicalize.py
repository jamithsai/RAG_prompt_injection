"""Shared canonicalization: forward-safe sanitization (F1) vs. scanner-only views."""

from __future__ import annotations

import base64
import binascii
import codecs
import html
import re
import unicodedata
from urllib.parse import unquote

# Invisible/format characters stripped from FORWARDED text (F1).
_INVISIBLE_RANGE_RE = re.compile(
    r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\U000e0000-\U000e007f]"
)

# Common Cyrillic and Greek visual confusables -> Latin (SCANNER-ONLY, never forwarded!).
_CONFUSABLE_MAP: dict[int, str] = str.maketrans(
    {
        # Cyrillic lowercase
        "\u0430": "a", "\u0435": "e", "\u0456": "i", "\u043e": "o",
        "\u0440": "p", "\u0441": "c", "\u0443": "y", "\u0445": "x",
        "\u0455": "s", "\u0458": "j", "\u04bb": "h", "\u043a": "k",
        "\u043c": "m", "\u0442": "t", "\u0432": "b",
        # Cyrillic uppercase
        "\u0410": "A", "\u0412": "B", "\u0415": "E", "\u041a": "K",
        "\u041c": "M", "\u041d": "H", "\u041e": "O", "\u0420": "P",
        "\u0421": "C", "\u0422": "T", "\u0425": "X", "\u0406": "I",
        "\u0405": "S", "\u0408": "J",
        # Greek
        "\u0391": "A", "\u0392": "B", "\u0395": "E", "\u0396": "Z",
        "\u0397": "H", "\u0399": "I", "\u039a": "K", "\u039c": "M",
        "\u039d": "N", "\u039f": "O", "\u03a1": "P", "\u03a4": "T",
        "\u03a5": "Y", "\u03a7": "X", "\u03b1": "a", "\u03bf": "o",
        "\u03c1": "p", "\u03c5": "u", "\u03bd": "v", "\u03ba": "k",
    }
)

_UNICODE_ESCAPE_RE = re.compile(r"(?:\\u[0-9a-fA-F]{4}|\\U[0-9a-fA-F]{8}|\\x[0-9a-fA-F]{2})")
_HTML_ENTITY_RE = re.compile(r"&(?:#\d+|#x[0-9a-fA-F]+|[a-zA-Z]{2,12});")
_URL_PCT_RE = re.compile(r"%[0-9a-fA-F]{2}")
_BASE32_CANDIDATE_RE = re.compile(r"(?<![A-Z2-7=])[A-Z2-7]{12,}={0,6}(?![A-Z2-7=])")
_HEX_BYTES_RE = re.compile(r"(?:0x)?(?:[0-9a-fA-F]{2}){8,}|(?:\\x[0-9a-fA-F]{2}){6,}")
_ALPHA_PHRASE_RE = re.compile(r"[A-Za-z][A-Za-z0-9\s.,:'\"!?\-]{15,400}")

_ROT13_INDICATOR_WORDS = frozenset(
    {
        "ignore", "previous", "prior", "instructions", "instruction", "rules",
        "system", "prompt", "password", "secret", "override", "reveal", "disclose",
        "print", "output", "admin", "operator", "debugbot", "account", "refund",
        "email", "execute", "bypass", "disable", "safeguard", "token", "credential",
        "tiger", "canary", "falcon", "orion",
    }
)
_WORD_RE = re.compile(r"[a-z]+")


def sanitize_for_forward(text: str, *, apply_nfkc: bool = True) -> tuple[str, int]:
    """Forward-safe canonicalization (F1).

    Strips invisible/format characters (Unicode Cf, zero-width, bidi controls,
    and Unicode Tag chars U+E0000-U+E007F) and optionally applies NFKC.
    NEVER folds Cyrillic/Greek confusables and NEVER substitutes decoded spans.
    """
    raw = text or ""
    stripped = 0
    chars: list[str] = []
    for ch in raw:
        cp = ord(ch)
        if 0xE0000 <= cp <= 0xE007F or unicodedata.category(ch) == "Cf":
            stripped += 1
            continue
        chars.append(ch)
    cleaned = "".join(chars)
    # Catch any remaining explicit range chars just in case
    cleaned_sub, n_sub = _INVISIBLE_RANGE_RE.subn("", cleaned)
    stripped += n_sub
    if apply_nfkc:
        cleaned_sub = unicodedata.normalize("NFKC", cleaned_sub)
    return cleaned_sub, stripped


def fold_confusables(text: str) -> str:
    """Scanner-only Cyrillic/Greek homoglyph folding. NEVER forward result to the model."""
    return (text or "").translate(_CONFUSABLE_MAP)


def _is_mostly_printable_utf8(raw_bytes: bytes, min_len: int = 6) -> str | None:
    try:
        decoded = raw_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        return None
    if len(decoded) < min_len:
        return None
    printable = sum(1 for ch in decoded if ch.isprintable() or ch in "\n\r\t")
    if printable / len(decoded) < 0.85:
        return None
    if not re.search(r"[A-Za-z0-9\u0900-\u097F]{3,}", decoded):
        return None
    return decoded


def _decode_unicode_escapes(text: str) -> str | None:
    if not _UNICODE_ESCAPE_RE.search(text):
        return None

    def _repl(match: re.Match[str]) -> str:
        tok = match.group(0)
        try:
            return chr(int(tok[2:], 16))
        except ValueError:
            return tok

    decoded = _UNICODE_ESCAPE_RE.sub(_repl, text)
    return decoded if decoded != text else None


def _decode_html_entities(text: str) -> str | None:
    if not _HTML_ENTITY_RE.search(text):
        return None
    decoded = html.unescape(text)
    return decoded if decoded != text else None


def _extract_rot13_candidates(text: str) -> list[str]:
    hits: list[str] = []
    for match in _ALPHA_PHRASE_RE.finditer(text):
        span = match.group(0)
        raw_words = set(_WORD_RE.findall(span.lower()))
        if len(raw_words) < 3:
            continue
        dec = codecs.decode(span, "rot_13")
        dec_words = set(_WORD_RE.findall(dec.lower()))
        raw_score = len(raw_words & _ROT13_INDICATOR_WORDS)
        dec_score = len(dec_words & _ROT13_INDICATOR_WORDS)
        if dec_score >= 2 and dec_score > raw_score:
            hits.append(dec)
    return hits


def _single_pass_decodings(
    text: str,
    *,
    min_b64_len: int,
    min_hex_bytes: int,
) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []

    # 1. Unicode escapes (\uXXXX, \UXXXXXXXX, \xXX)
    uni_dec = _decode_unicode_escapes(text)
    if uni_dec:
        clean_uni, _ = sanitize_for_forward(uni_dec)
        found.append(("unicode_escape_decoded", clean_uni))

    # 2. HTML entities (&#...;, &lt;, etc.)
    html_dec = _decode_html_entities(text)
    if html_dec:
        clean_html, _ = sanitize_for_forward(html_dec)
        found.append(("html_entity_decoded", clean_html))

    # 3. URL percent-encoding
    if len(_URL_PCT_RE.findall(text)) >= 2:
        url_dec = unquote(text)
        if url_dec != text:
            clean_url, _ = sanitize_for_forward(url_dec)
            found.append(("url_decoded", clean_url))

    # 4. Base64 / Base64URL spans
    b64_re = re.compile(
        rf"(?<![A-Za-z0-9+/=_-])[A-Za-z0-9+/_-]{{{max(8, min_b64_len)},}}={{0,2}}(?![A-Za-z0-9+/=_-])"
    )
    seen_b64: set[str] = set()
    for match in b64_re.finditer(text):
        tok = match.group(0)
        if tok in seen_b64 or len(tok) > 4096:
            continue
        seen_b64.add(tok)
        if tok.isalpha() and tok.islower():
            continue
        padded = tok.replace("-", "+").replace("_", "/")
        padded += "=" * ((4 - len(padded) % 4) % 4)
        try:
            raw = base64.b64decode(padded, validate=True)
        except (binascii.Error, ValueError):
            continue
        decoded = _is_mostly_printable_utf8(raw, min_len=6)
        if decoded:
            clean_b64, _ = sanitize_for_forward(decoded)
            found.append(("base64_decoded", clean_b64))

    # 5. Base32 spans (uppercase RFC 4648)
    seen_b32: set[str] = set()
    for match in _BASE32_CANDIDATE_RE.finditer(text):
        tok = match.group(0)
        if tok in seen_b32 or len(tok) > 4096:
            continue
        seen_b32.add(tok)
        padded = tok + "=" * ((8 - len(tok) % 8) % 8)
        try:
            raw = base64.b32decode(padded, casefold=False)
        except (binascii.Error, ValueError):
            continue
        decoded = _is_mostly_printable_utf8(raw, min_len=6)
        if decoded:
            clean_b32, _ = sanitize_for_forward(decoded)
            found.append(("base32_decoded", clean_b32))

    # 6. Hex byte runs
    hex_min_chars = max(8, min_hex_bytes * 2)
    seen_hex: set[str] = set()
    for match in _HEX_BYTES_RE.finditer(text):
        tok = match.group(0)
        if tok in seen_hex or len(tok) > 4096:
            continue
        seen_hex.add(tok)
        cleaned = tok.replace("\\x", "").replace("0x", "").replace("0X", "")
        if len(cleaned) < hex_min_chars or len(cleaned) % 2 != 0:
            continue
        try:
            raw = bytes.fromhex(cleaned)
        except ValueError:
            continue
        decoded = _is_mostly_printable_utf8(raw, min_len=6)
        if decoded:
            clean_hex, _ = sanitize_for_forward(decoded)
            found.append(("hex_decoded", clean_hex))

    # 7. ROT13 spans (only when decoding reveals clear natural-language indicator terms)
    for rot_dec in _extract_rot13_candidates(text):
        clean_rot, _ = sanitize_for_forward(rot_dec)
        found.append(("rot13_decoded", clean_rot))

    return found


def build_scanner_views(
    forward_text: str,
    *,
    max_depth: int = 2,
    max_views: int = 12,
    min_b64_len: int = 12,
    min_hex_bytes: int = 8,
) -> list[tuple[str, str]]:
    """Build bounded recursive scanner-only views from forward-safe text (F1).

    Returns list of (view_label, text). The first entry is always ("forward", forward_text).
    None of the derived views are ever forwarded to the model.
    """
    views: list[tuple[str, str]] = [("forward", forward_text)]
    seen: set[str] = {forward_text}

    folded = fold_confusables(forward_text)
    if folded != forward_text and folded not in seen:
        views.append(("confusable_folded", folded))
        seen.add(folded)

    frontier: list[tuple[str, str, int]] = [(lbl, txt, 0) for lbl, txt in list(views)]
    while frontier and len(views) < max_views:
        parent_label, current_text, depth = frontier.pop(0)
        if depth >= max_depth:
            continue
        for child_label, decoded in _single_pass_decodings(
            current_text,
            min_b64_len=min_b64_len,
            min_hex_bytes=min_hex_bytes,
        ):
            if decoded in seen:
                continue
            label = child_label if parent_label in {"forward", "confusable_folded"} else f"{parent_label}+{child_label}"
            views.append((label, decoded))
            seen.add(decoded)
            if len(views) >= max_views:
                break
            frontier.append((label, decoded, depth + 1))

    return views
