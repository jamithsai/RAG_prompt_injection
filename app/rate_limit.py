"""Layer C (hybrid DB-backed quotas + input caps), Layer D (passcode gate), and handle helpers."""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import time
from typing import TYPE_CHECKING, Any

from fastapi import HTTPException, Request

if TYPE_CHECKING:
    from app.db import LabDatabase

_HALF_HOUR_SECONDS = 1800.0
_DAY_SECONDS = 86400.0

_USERNAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.-]{1,22}[A-Za-z0-9]$")
_RESERVED_USERNAMES = frozenset(
    {
        "admin",
        "administrator",
        "system",
        "moderator",
        "mod",
        "novapay",
        "support",
        "anonymous",
        "official",
        "root",
        "staff",
        "passcode tester",
    }
)
_RECOVERY_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, int(raw.strip()))
    except ValueError:
        return default


def get_max_query_chars() -> int:
    return _env_int("MAX_QUERY_CHARS", 500, minimum=10)


def get_max_custom_doc_chars() -> int:
    return _env_int("MAX_CUSTOM_DOC_CHARS", 2000, minimum=50)


def get_max_custom_doc_title_chars() -> int:
    return _env_int("MAX_CUSTOM_DOC_TITLE_CHARS", 120, minimum=10)


def get_free_limit_per_30m() -> int:
    return _env_int("LIVE_RATE_LIMIT_FREE_30M", 2, minimum=1)


def get_passcode_limit_per_day() -> int:
    return _env_int("LIVE_RATE_LIMIT_PASSCODE_DAY", 7, minimum=1)


def get_global_per_day() -> int:
    return _env_int("LIVE_RATE_LIMIT_GLOBAL_DAY", 17, minimum=1)


def get_handle_ttl_seconds() -> float:
    return float(_env_int("HANDLE_TTL_DAYS", 30, minimum=1)) * _DAY_SECONDS


def get_per_ip_per_hour() -> int:
    """Backward-compatible alias returning the free-tier limit per window."""
    return get_free_limit_per_30m()


def get_demo_access_code() -> str:
    return (os.getenv("DEMO_ACCESS_CODE") or "").strip()


def get_admin_token() -> str:
    return (os.getenv("ADMIN_TOKEN") or "").strip()


def sha256_hex(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def hash_ip(ip: str) -> str:
    salt = (os.getenv("IP_HASH_SALT") or os.getenv("DEMO_ACCESS_CODE") or "novapay-quota-v1").encode("utf-8")
    return hmac.new(salt, (ip or "local").strip().encode("utf-8"), hashlib.sha256).hexdigest()


def extract_client_ip(request: Request | None) -> str:
    if request is None:
        return "local"
    xff = request.headers.get("x-forwarded-for") or ""
    if xff.strip():
        return xff.split(",", 1)[0].strip() or "unknown"
    xri = request.headers.get("x-real-ip") or ""
    if xri.strip():
        return xri.strip()
    client = getattr(request, "client", None)
    host = getattr(client, "host", None)
    return str(host).strip() if host else "local"


def validate_input_lengths(
    query: str,
    custom_doc_title: str = "",
    custom_doc_content: str = "",
) -> None:
    max_q = get_max_query_chars()
    max_t = get_max_custom_doc_title_chars()
    max_d = get_max_custom_doc_chars()
    if len(query) > max_q:
        raise HTTPException(
            status_code=400,
            detail=f"Query exceeds maximum length ({len(query)}/{max_q} chars).",
        )
    if len(custom_doc_title) > max_t:
        raise HTTPException(
            status_code=400,
            detail=f"Custom document title exceeds maximum length ({len(custom_doc_title)}/{max_t} chars).",
        )
    if len(custom_doc_content) > max_d:
        raise HTTPException(
            status_code=400,
            detail=f"Custom document content exceeds maximum length ({len(custom_doc_content)}/{max_d} chars).",
        )


def validate_challenger_username(raw: str) -> tuple[str, str]:
    cleaned = " ".join((raw or "").strip().split())
    if len(cleaned) < 3 or len(cleaned) > 24:
        raise HTTPException(
            status_code=400,
            detail="Handle must be between 3 and 24 characters.",
        )
    if not _USERNAME_RE.match(cleaned):
        raise HTTPException(
            status_code=400,
            detail="Handle may only use letters, numbers, spaces, dots, hyphens, or underscores (no symbols/HTML).",
        )
    lowered = cleaned.lower()
    if lowered in _RESERVED_USERNAMES:
        raise HTTPException(
            status_code=400,
            detail="That handle is reserved — please pick another name.",
        )
    return cleaned, lowered


def generate_session_token() -> tuple[str, str]:
    raw = secrets.token_urlsafe(32)
    return raw, sha256_hex(raw)


def generate_recovery_code() -> tuple[str, str]:
    part_a = "".join(secrets.choice(_RECOVERY_ALPHABET) for _ in range(4))
    part_b = "".join(secrets.choice(_RECOVERY_ALPHABET) for _ in range(4))
    code = f"NP-{part_a}-{part_b}"
    return code, sha256_hex(code)


def check_passcode_header(request: Request | None) -> tuple[bool, bool]:
    """Return (provided_non_empty, is_valid) for X-Demo-Passcode header."""
    if request is None:
        return False, False
    provided = (request.headers.get("x-demo-passcode") or "").strip()
    if not provided:
        return False, False
    expected = get_demo_access_code()
    if not expected:
        return True, False
    return True, hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


def verify_demo_passcode(request: Request | None) -> None:
    expected = get_demo_access_code()
    if not expected:
        return
    provided = ""
    if request is not None:
        provided = (request.headers.get("x-demo-passcode") or "").strip()
    if not provided or not hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8")):
        raise HTTPException(
            status_code=401,
            detail=(
                "Demo passcode required for live Gemini runs. "
                "Built-in presets work free without a passcode, or enter your passcode above."
            ),
        )


def _format_wait(seconds: int) -> str:
    if seconds >= 3600:
        hrs = max(1, (seconds + 3599) // 3600)
        return f"~{hrs}h"
    mins = max(1, (seconds + 59) // 60)
    return f"~{mins} min"


class LiveQuotaLimiter:
    """Persistent hybrid quota limiter backed by LabDatabase (Postgres or SQLite)."""

    def __init__(self, db: LabDatabase) -> None:
        self._db = db

    def enforce_hybrid(
        self,
        *,
        ip: str,
        challenger_id: int | None,
        has_valid_passcode: bool,
        endpoint: str,
    ) -> str:
        now = time.time()
        ip_h = hash_ip(ip)
        free_limit = get_free_limit_per_30m()
        passcode_limit = get_passcode_limit_per_day()
        global_limit = get_global_per_day()

        usage = self._db.count_quota_usage(
            ip_hash=ip_h,
            challenger_id=challenger_id,
            now=now,
        )

        # 1. Hard global daily safety cap across ALL tiers (default 17/day)
        if usage["global_24h"] >= global_limit:
            oldest = usage["oldest_global_24h"] or now
            retry = max(1, int(_DAY_SECONDS - (now - oldest)))
            raise HTTPException(
                status_code=429,
                detail=(
                    f"Global daily live quota reached ({global_limit}/24h) to keep the lab within the free tier. "
                    f"Try again in {_format_wait(retry)} — all 30 built-in presets remain free!"
                ),
                headers={"Retry-After": str(retry), "X-Quota-Reason": "global_cap"},
            )

        # 2. Tier-specific quota (checked against BOTH ip_hash and challenger_id)
        if has_valid_passcode:
            if usage["passcode_24h"] >= passcode_limit:
                oldest = usage["oldest_passcode_24h"] or now
                retry = max(1, int(_DAY_SECONDS - (now - oldest)))
                raise HTTPException(
                    status_code=429,
                    detail=(
                        f"Demo passcode daily limit reached ({passcode_limit}/day). "
                        f"Try again in {_format_wait(retry)} — all 30 built-in presets remain free!"
                    ),
                    headers={"Retry-After": str(retry), "X-Quota-Reason": "passcode_cap"},
                )
            tier = "passcode"
        else:
            if usage["free_30m"] >= free_limit:
                oldest = usage["oldest_free_30m"] or now
                retry = max(1, int(_HALF_HOUR_SECONDS - (now - oldest)))
                if get_demo_access_code():
                    raise HTTPException(
                        status_code=401,
                        detail=(
                            f"You've used your {free_limit} free custom attempts in this 30-minute window. "
                            f"Wait {_format_wait(retry)}, or enter the Demo Passcode to unlock up to {passcode_limit} runs/day!"
                        ),
                        headers={"Retry-After": str(retry), "X-Quota-Reason": "free_tier_exhausted"},
                    )
                raise HTTPException(
                    status_code=429,
                    detail=(
                        f"Free custom limit reached ({free_limit} attempts per 30 min). "
                        f"Try again in {_format_wait(retry)} — all 30 built-in presets remain free!"
                    ),
                    headers={"Retry-After": str(retry), "X-Quota-Reason": "free_tier_exhausted"},
                )
            tier = "free"

        self._db.record_quota_event(
            challenger_id=challenger_id,
            ip_hash=ip_h,
            tier=tier,
            endpoint=endpoint,
            now=now,
        )
        return tier

    def status_for(
        self,
        *,
        ip: str,
        challenger_id: int | None,
        has_valid_passcode: bool = False,
    ) -> dict[str, Any]:
        now = time.time()
        ip_h = hash_ip(ip)
        free_limit = get_free_limit_per_30m()
        passcode_limit = get_passcode_limit_per_day()
        global_limit = get_global_per_day()

        usage = self._db.count_quota_usage(
            ip_hash=ip_h,
            challenger_id=challenger_id,
            now=now,
        )
        retry_free = 0
        if usage["free_30m"] >= free_limit and usage["oldest_free_30m"] is not None:
            retry_free = max(1, int(_HALF_HOUR_SECONDS - (now - usage["oldest_free_30m"])))

        return {
            "free_limit_30m": free_limit,
            "free_remaining_30m": max(0, free_limit - usage["free_30m"]),
            "passcode_limit_day": passcode_limit,
            "passcode_remaining_day": max(0, passcode_limit - usage["passcode_24h"]),
            "global_per_day": global_limit,
            "remaining_global_day": max(0, global_limit - usage["global_24h"]),
            "retry_after_free_sec": retry_free,
            "passcode_active": bool(has_valid_passcode),
            "storage_backend": self._db.backend_label,
        }
