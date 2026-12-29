"""Layer C (per-IP/global quotas + input caps) and Layer D (demo passcode gate)."""

from __future__ import annotations

import hmac
import os
import threading
import time
from collections import deque
from typing import Any

from fastapi import HTTPException, Request

_HOUR_SECONDS = 3600.0
_DAY_SECONDS = 86400.0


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


def get_per_ip_per_hour() -> int:
    return _env_int("LIVE_RATE_LIMIT_PER_IP_HOUR", 5, minimum=1)


def get_global_per_day() -> int:
    return _env_int("LIVE_RATE_LIMIT_GLOBAL_DAY", 25, minimum=1)


def get_demo_access_code() -> str:
    return (os.getenv("DEMO_ACCESS_CODE") or "").strip()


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


class LiveQuotaLimiter:
    """Thread-safe sliding-window per-IP (1h) and global (24h) quota limiter."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ip_hits: dict[str, deque[float]] = {}
        self._global_hits: deque[float] = deque()

    def _prune(self, now: float, ip: str | None = None) -> None:
        while self._global_hits and now - self._global_hits[0] >= _DAY_SECONDS:
            self._global_hits.popleft()
        if ip is not None and ip in self._ip_hits:
            dq = self._ip_hits[ip]
            while dq and now - dq[0] >= _HOUR_SECONDS:
                dq.popleft()
            if not dq:
                self._ip_hits.pop(ip, None)

    def check_and_consume(self, ip: str) -> tuple[bool, int, str]:
        now = time.time()
        ip_limit = get_per_ip_per_hour()
        global_limit = get_global_per_day()
        with self._lock:
            self._prune(now, ip)
            if len(self._global_hits) >= global_limit:
                retry = max(1, int(_DAY_SECONDS - (now - self._global_hits[0])))
                return (
                    False,
                    retry,
                    f"Global daily live demo quota reached ({global_limit}/24h). All 30 built-in presets remain free.",
                )
            dq = self._ip_hits.get(ip)
            if dq is not None and len(dq) >= ip_limit:
                retry = max(1, int(_HOUR_SECONDS - (now - dq[0])))
                return (
                    False,
                    retry,
                    f"Per-IP hourly live limit reached ({ip_limit}/hour). All 30 built-in presets remain free.",
                )
            if dq is None:
                dq = deque()
                self._ip_hits[ip] = dq
            dq.append(now)
            self._global_hits.append(now)
            return True, 0, ""

    def enforce(self, ip: str) -> None:
        allowed, retry_after, reason = self.check_and_consume(ip)
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail=reason,
                headers={"Retry-After": str(retry_after)},
            )

    def remaining_for_ip(self, ip: str) -> dict[str, Any]:
        now = time.time()
        ip_limit = get_per_ip_per_hour()
        global_limit = get_global_per_day()
        with self._lock:
            self._prune(now, ip)
            used_ip = len(self._ip_hits.get(ip, ()))
            used_global = len(self._global_hits)
            return {
                "per_ip_per_hour": ip_limit,
                "global_per_day": global_limit,
                "remaining_ip_hour": max(0, ip_limit - used_ip),
                "remaining_global_day": max(0, global_limit - used_global),
            }
