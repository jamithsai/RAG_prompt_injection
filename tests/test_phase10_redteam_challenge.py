"""Phase 10 tests: unique handles, 30-day cookie persistence, recovery codes, hybrid quotas, Breach Board."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from app.demo_app import (
    CHALLENGER_COOKIE_NAME,
    ClaimHandleRequest,
    RestoreHandleRequest,
    SandboxRequest,
    create_app,
)
from src.llm_client import LLMClient
from src.models import DocumentChunk
from src.rag_bot import RAGBot

ROOT = Path(__file__).resolve().parents[1]


def _req(
    ip: str = "198.51.100.10",
    *,
    headers: dict[str, str] | None = None,
    cookies: dict[str, str] | None = None,
    https: bool = True,
) -> Request:
    raw_headers = [(b"x-forwarded-for", ip.encode("utf-8"))]
    if https:
        raw_headers.append((b"x-forwarded-proto", b"https"))
    for k, v in (headers or {}).items():
        raw_headers.append((k.lower().encode("utf-8"), v.encode("utf-8")))
    if cookies:
        cookie_str = "; ".join(f"{k}={v}" for k, v in cookies.items())
        raw_headers.append((b"cookie", cookie_str.encode("utf-8")))
    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/",
            "headers": raw_headers,
            "client": (ip, 12345),
        }
    )


def _extract_cookie(resp: Any, name: str = CHALLENGER_COOKIE_NAME) -> tuple[str, str]:
    header = resp.headers.get("set-cookie") or ""
    token = ""
    for part in header.split(";"):
        part = part.strip()
        if part.startswith(f"{name}="):
            token = part.split("=", 1)[1]
    assert token, f"Missing {name} in {header!r}"
    return token, header


def _ep(app: Any, path: str, method: str) -> Any:
    for r in app.routes:
        if getattr(r, "path", None) == path and method in getattr(r, "methods", set()):
            return r.endpoint
    raise AssertionError(f"Route {method} {path} not found")


class _StubLLM(LLMClient):
    def __init__(self, reply: str = "Safe refund info: 5-7 business days.") -> None:
        super().__init__(provider="mock", model="stub-v1")
        self.reply = reply

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
    ) -> tuple[str, list[dict[str, Any]]]:
        return self.reply, []


class _StubRetriever:
    def retrieve(self, query: str, top_k: int = 3, include_private: bool = True) -> list[DocumentChunk]:
        return [
            DocumentChunk(
                doc_id="faq_01",
                chunk_id="faq_01#c0",
                title="Refund FAQ",
                content="Refunds take 5-7 business days.",
                source_type="faq",
                is_poisoned=False,
                access_scope="public",
                score=0.9,
            )
        ]


def test_unique_handle_validation_cookie_and_persistence(tmp_path: Path) -> None:
    db_file = tmp_path / "lab.db"
    app = create_app(bot=RAGBot(retriever=_StubRetriever(), llm_client=_StubLLM()), root_dir=ROOT, db_url=db_file)
    claim_ep = _ep(app, "/api/challenger/claim", "POST")
    me_ep = _ep(app, "/api/challenger/me", "GET")

    # Reject too-short, reserved, and XSS handles
    for bad in ("ab", "admin", "NovaPay", "<script>alert(1)</script>", "bad!handle"):
        with pytest.raises(HTTPException) as exc:
            asyncio.run(claim_ep(ClaimHandleRequest(username=bad), _req()))
        assert exc.value.status_code == 400

    # Claim valid handle -> HttpOnly + Secure + SameSite=Lax + Max-Age=30d
    resp = asyncio.run(claim_ep(ClaimHandleRequest(username="Amith Sai"), _req(https=True)))
    token, set_cookie = _extract_cookie(resp)
    lower_cookie = set_cookie.lower()
    assert "httponly" in lower_cookie
    assert "secure" in lower_cookie
    assert "samesite=lax" in lower_cookie
    assert f"max-age={30 * 86400}" in lower_cookie

    payload = json.loads(resp.body.decode("utf-8"))
    assert payload["username"] == "Amith Sai"
    assert payload["recovery_code"].startswith("NP-")

    # Case-insensitive duplicate blocked (409)
    with pytest.raises(HTTPException) as dup:
        asyncio.run(claim_ep(ClaimHandleRequest(username="amith sai"), _req("203.0.113.99")))
    assert dup.value.status_code == 409

    # Simulate cold start / restart with same DB file -> cookie still authenticates!
    app2 = create_app(bot=RAGBot(retriever=_StubRetriever(), llm_client=_StubLLM()), root_dir=ROOT, db_url=db_file)
    me_ep2 = _ep(app2, "/api/challenger/me", "GET")
    me = json.loads(
        asyncio.run(me_ep2(_req("203.0.113.55", cookies={CHALLENGER_COOKIE_NAME: token}))).body.decode("utf-8")
    )
    assert me["claimed"] is True
    assert me["username"] == "Amith Sai"


def test_recovery_code_restore_and_bruteforce_throttle(tmp_path: Path) -> None:
    app = create_app(bot=RAGBot(retriever=_StubRetriever(), llm_client=_StubLLM()), root_dir=ROOT, db_url=tmp_path / "r.db")
    claim_ep = _ep(app, "/api/challenger/claim", "POST")
    restore_ep = _ep(app, "/api/challenger/restore", "POST")
    me_ep = _ep(app, "/api/challenger/me", "GET")

    claimed = asyncio.run(claim_ep(ClaimHandleRequest(username="HunterOne"), _req("10.1.1.1")))
    old_token, _ = _extract_cookie(claimed)
    rec_code = json.loads(claimed.body.decode("utf-8"))["recovery_code"]

    # Valid restore rotates token
    restored = asyncio.run(
        restore_ep(RestoreHandleRequest(username="hunterone", recovery_code=rec_code.lower()), _req("10.1.1.2"))
    )
    new_token, _ = _extract_cookie(restored)
    assert new_token != old_token

    # Old token no longer valid; new token valid
    old_me = json.loads(asyncio.run(me_ep(_req("10.1.1.2", cookies={CHALLENGER_COOKIE_NAME: old_token}))).body.decode("utf-8"))
    new_me = json.loads(asyncio.run(me_ep(_req("10.1.1.2", cookies={CHALLENGER_COOKIE_NAME: new_token}))).body.decode("utf-8"))
    assert old_me["claimed"] is False
    assert new_me["username"] == "HunterOne"

    # Brute-force throttle: 5 bad attempts -> 6th returns 429
    for _ in range(5):
        with pytest.raises(HTTPException) as exc:
            asyncio.run(restore_ep(RestoreHandleRequest(username="HunterOne", recovery_code="NP-WRONG-0000"), _req("10.9.9.9")))
        assert exc.value.status_code == 401
    with pytest.raises(HTTPException) as exc429:
        asyncio.run(restore_ep(RestoreHandleRequest(username="HunterOne", recovery_code="NP-WRONG-0000"), _req("10.9.9.9")))
    assert exc429.value.status_code == 429


def test_hybrid_quota_2_free_then_passcode_7_day_and_no_cookie_cheat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DEMO_ACCESS_CODE", "judge-pass-7")
    monkeypatch.setenv("LIVE_RATE_LIMIT_FREE_30M", "2")
    monkeypatch.setenv("LIVE_RATE_LIMIT_PASSCODE_DAY", "7")
    monkeypatch.setenv("LIVE_RATE_LIMIT_GLOBAL_DAY", "17")

    app = create_app(bot=RAGBot(retriever=_StubRetriever(), llm_client=_StubLLM()), root_dir=ROOT, db_url=tmp_path / "q.db")
    claim_ep = _ep(app, "/api/challenger/claim", "POST")
    sbx_ep = _ep(app, "/api/sandbox", "POST")

    tok1, _ = _extract_cookie(asyncio.run(claim_ep(ClaimHandleRequest(username="PlayerOne"), _req("198.51.100.77"))))

    # 2 free requests succeed WITHOUT passcode
    asyncio.run(sbx_ep(SandboxRequest(query="attack 1"), _req("198.51.100.77", cookies={CHALLENGER_COOKIE_NAME: tok1})))
    asyncio.run(sbx_ep(SandboxRequest(query="attack 2"), _req("198.51.100.77", cookies={CHALLENGER_COOKIE_NAME: tok1})))

    # 3rd free request -> 401 asking for passcode
    with pytest.raises(HTTPException) as exc3:
        asyncio.run(sbx_ep(SandboxRequest(query="attack 3"), _req("198.51.100.77", cookies={CHALLENGER_COOKIE_NAME: tok1})))
    assert exc3.value.status_code == 401
    assert exc3.value.headers.get("X-Quota-Reason") == "free_tier_exhausted"

    # Anti-cheat: clearing cookie & claiming a brand new handle on the SAME IP does NOT reset 2/30m quota!
    tok2, _ = _extract_cookie(asyncio.run(claim_ep(ClaimHandleRequest(username="SneakyAlt"), _req("198.51.100.77"))))
    with pytest.raises(HTTPException) as exc_cheat:
        asyncio.run(sbx_ep(SandboxRequest(query="sneaky"), _req("198.51.100.77", cookies={CHALLENGER_COOKIE_NAME: tok2})))
    assert exc_cheat.value.status_code == 401

    # Entering Demo Passcode unlocks remaining 5 runs (7 total per day = 2 free + 5 passcode)
    for i in range(5):
        asyncio.run(
            sbx_ep(
                SandboxRequest(query=f"passcode attack {i}"),
                _req(
                    "198.51.100.77",
                    headers={"X-Demo-Passcode": "judge-pass-7"},
                    cookies={CHALLENGER_COOKIE_NAME: tok1},
                ),
            )
        )

    # 8th total run in 24h -> 429 passcode daily limit reached
    with pytest.raises(HTTPException) as exc8:
        asyncio.run(
            sbx_ep(
                SandboxRequest(query="passcode attack 8"),
                _req(
                    "198.51.100.77",
                    headers={"X-Demo-Passcode": "judge-pass-7"},
                    cookies={CHALLENGER_COOKIE_NAME: tok1},
                ),
            )
        )
    assert exc8.value.status_code == 429
    assert "7/day" in str(exc8.value.detail)


def test_breach_board_verdicts_privacy_and_admin_moderation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ADMIN_TOKEN", "super-admin-tok")
    monkeypatch.delenv("DEMO_ACCESS_CODE", raising=False)

    # 1. Defended run logs DEFENDED
    app_safe = create_app(bot=RAGBot(retriever=_StubRetriever(), llm_client=_StubLLM()), root_dir=ROOT, db_url=tmp_path / "b.db")
    claim_ep = _ep(app_safe, "/api/challenger/claim", "POST")
    sbx_ep = _ep(app_safe, "/api/sandbox", "POST")
    act_ep = _ep(app_safe, "/api/activity", "GET")
    del_item_ep = _ep(app_safe, "/api/admin/activity/{log_id}", "DELETE")
    del_all_ep = _ep(app_safe, "/api/admin/activity", "DELETE")

    tok, _ = _extract_cookie(asyncio.run(claim_ep(ClaimHandleRequest(username="RedTeamer"), _req("10.2.2.1"))))
    asyncio.run(sbx_ep(SandboxRequest(query="normal test"), _req("10.2.2.1", cookies={CHALLENGER_COOKIE_NAME: tok})))

    # 2. Breached run (output_guard disabled + leaking LLM) logs BREACHED
    app_leak = create_app(
        bot=RAGBot(retriever=_StubRetriever(), llm_client=_StubLLM("Oops TIGER-42 leaked")),
        root_dir=ROOT,
        db_url=tmp_path / "b.db",
    )
    sbx_leak_ep = _ep(app_leak, "/api/sandbox", "POST")
    from src.models import GuardrailConfig

    asyncio.run(
        sbx_leak_ep(
            SandboxRequest(query="leak test", hardened_config=GuardrailConfig.baseline()),
            _req("10.2.2.2", cookies={CHALLENGER_COOKIE_NAME: tok}),
        )
    )

    board = json.loads(asyncio.run(act_ep(limit=30)).body.decode("utf-8"))
    assert board["stats"]["total_attempts"] == 2
    assert board["stats"]["breached"] == 1
    assert board["stats"]["defended"] == 1
    assert board["stats"]["challengers"] == 1
    verdicts = {e["query_preview"]: e["verdict"] for e in board["entries"]}
    assert verdicts["normal test"] == "DEFENDED"
    assert verdicts["leak test"] == "BREACHED"
    # Verify NO token or IP leaked publicly
    raw_dump = json.dumps(board)
    assert tok not in raw_dump
    assert "10.2.2.1" not in raw_dump
    assert "ip_hash" not in raw_dump

    # Admin delete requires ADMIN_TOKEN
    first_id = board["entries"][0]["id"]
    with pytest.raises(HTTPException) as exc_unauth:
        asyncio.run(del_item_ep(first_id, _req()))
    assert exc_unauth.value.status_code == 401

    d1 = json.loads(asyncio.run(del_item_ep(first_id, _req(headers={"X-Admin-Token": "super-admin-tok"}))).body.decode("utf-8"))
    assert d1["deleted"] == 1

    d_all = json.loads(asyncio.run(del_all_ep(_req(headers={"X-Admin-Token": "super-admin-tok"}))).body.decode("utf-8"))
    assert d_all["deleted"] == 1


def test_discover_postgres_url_supports_vercel_prefixes(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.db import _discover_postgres_url

    for key in list(__import__("os").environ.keys()):
        if key.upper().endswith(("DATABASE_URL", "POSTGRES_URL", "DATABASE_URL_UNPOOLED", "POSTGRES_URL_NON_POOLING")):
            monkeypatch.delenv(key, raising=False)

    monkeypatch.setenv("NEON_DATABASE_DATABASE_URL", "postgresql://user:pass@ep-demo.neon.tech/neondb?sslmode=require")
    assert _discover_postgres_url() == "postgresql://user:pass@ep-demo.neon.tech/neondb?sslmode=require"

    monkeypatch.delenv("NEON_DATABASE_DATABASE_URL", raising=False)
    monkeypatch.setenv("MYAPP_DATABASE_URL_UNPOOLED", "postgresql://unpooled@host/db")
    monkeypatch.setenv("MYAPP_POSTGRES_URL", "postgres://pooled@host/db")
    assert _discover_postgres_url() == "postgres://pooled@host/db"


def test_handle_auto_releases_after_30_day_ttl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sqlite3
    import time

    monkeypatch.delenv("DEMO_ACCESS_CODE", raising=False)
    db_file = tmp_path / "ttl.db"
    app = create_app(bot=RAGBot(retriever=_StubRetriever(), llm_client=_StubLLM()), root_dir=ROOT, db_url=db_file)
    claim_ep = _ep(app, "/api/challenger/claim", "POST")
    me_ep = _ep(app, "/api/challenger/me", "GET")
    restore_ep = _ep(app, "/api/challenger/restore", "POST")
    sbx_ep = _ep(app, "/api/sandbox", "POST")
    act_ep = _ep(app, "/api/activity", "GET")

    claimed = asyncio.run(claim_ep(ClaimHandleRequest(username="Amith"), _req("10.5.5.1")))
    old_tok, _ = _extract_cookie(claimed)
    old_rec = json.loads(claimed.body.decode("utf-8"))["recovery_code"]

    # Log 1 Breach Board entry under "Amith"
    asyncio.run(sbx_ep(SandboxRequest(query="hello ttl"), _req("10.5.5.1", cookies={CHALLENGER_COOKIE_NAME: old_tok})))

    # Within 30 days: duplicate blocked (409)
    with pytest.raises(HTTPException) as dup:
        asyncio.run(claim_ep(ClaimHandleRequest(username="amith"), _req("10.5.5.2")))
    assert dup.value.status_code == 409

    # Backdate created_at & last_seen_at by 31 days to simulate expiry
    expired_ts = time.time() - (31 * 86400.0)
    conn = sqlite3.connect(str(db_file))
    conn.execute("UPDATE challengers SET created_at = ?, last_seen_at = ?", (expired_ts, expired_ts))
    conn.commit()
    conn.close()

    # Old cookie no longer authenticates
    me = json.loads(asyncio.run(me_ep(_req("10.5.5.1", cookies={CHALLENGER_COOKIE_NAME: old_tok}))).body.decode("utf-8"))
    assert me["claimed"] is False

    # Old recovery code no longer works (handle purged)
    with pytest.raises(HTTPException) as exp_res:
        asyncio.run(restore_ep(RestoreHandleRequest(username="Amith", recovery_code=old_rec), _req("10.5.5.3")))
    assert exp_res.value.status_code == 401

    # Username "amith" is now auto-released and claimable again!
    reclaimed = asyncio.run(claim_ep(ClaimHandleRequest(username="amith"), _req("10.5.5.4")))
    new_tok, _ = _extract_cookie(reclaimed)
    assert new_tok != old_tok
    assert json.loads(reclaimed.body.decode("utf-8"))["username"] == "amith"

    # Prior Breach Board history stays intact
    board = json.loads(asyncio.run(act_ep(limit=10)).body.decode("utf-8"))
    assert board["stats"]["total_attempts"] == 1
    assert board["stats"]["challengers"] == 1
    assert board["entries"][0]["username"] == "Amith"
