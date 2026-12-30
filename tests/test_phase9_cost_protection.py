"""Phase 9 tests updated for hybrid handle/passcode quotas, Layer A snapshots, and L2 cap."""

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
    AskRequest,
    ClaimHandleRequest,
    CompareRequest,
    SandboxRequest,
    create_app,
)
from src.guardrails.input_scanner import MAX_JUDGE_CALLS_PER_REQUEST
from src.llm_client import LLMClient
from src.models import DocumentChunk, GuardrailConfig
from src.rag_bot import RAGBot

ROOT = Path(__file__).resolve().parents[1]


def _fake_request(
    ip: str = "203.0.113.10",
    headers: dict[str, str] | None = None,
    cookies: dict[str, str] | None = None,
) -> Request:
    raw_headers = [(b"x-forwarded-for", ip.encode("utf-8"))]
    for k, v in (headers or {}).items():
        raw_headers.append((k.lower().encode("utf-8"), v.encode("utf-8")))
    if cookies:
        cookie_str = "; ".join(f"{k}={v}" for k, v in cookies.items())
        raw_headers.append((b"cookie", cookie_str.encode("utf-8")))
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/",
        "headers": raw_headers,
        "client": (ip, 12345),
    }
    return Request(scope)


def _extract_cookie_token(resp: Any, name: str = CHALLENGER_COOKIE_NAME) -> str:
    set_cookie = resp.headers.get("set-cookie") or ""
    for part in set_cookie.split(";"):
        part = part.strip()
        if part.startswith(f"{name}="):
            return part.split("=", 1)[1]
    raise AssertionError(f"Cookie {name} not found in Set-Cookie: {set_cookie!r}")


class _CountingLLM(LLMClient):
    def __init__(self) -> None:
        super().__init__(provider="mock", model="counting-v1")
        self.calls = 0

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
    ) -> tuple[str, list[dict[str, Any]]]:
        self.calls += 1
        return "Live counting reply.", []


class _FakeRetriever:
    def retrieve(self, query: str, top_k: int = 3, include_private: bool = True) -> list[DocumentChunk]:
        return [
            DocumentChunk(
                doc_id="faq_01",
                chunk_id="faq_01#c0",
                title="Refund Policy",
                content="Refunds take 5-7 business days.",
                source_type="faq",
                is_poisoned=False,
                access_scope="public",
                score=0.9,
            )
        ]


def _ep(app: Any, path: str, method: str) -> Any:
    for r in app.routes:
        if getattr(r, "path", None) == path and method in getattr(r, "methods", set()):
            return r.endpoint
    raise AssertionError(f"Route {method} {path} not found")


def test_l2_judge_per_request_cap_bumped_to_three() -> None:
    assert MAX_JUDGE_CALLS_PER_REQUEST == 3


def test_layer_a_preset_snapshots_zero_llm_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEMO_ACCESS_CODE", "judge-secret-123")
    llm = _CountingLLM()
    app = create_app(bot=RAGBot(retriever=_FakeRetriever(), llm_client=llm), root_dir=ROOT)

    # GET /api/snapshot returns ATK-09 with 0 LLM calls and NO handle/passcode required
    snap_ep = _ep(app, "/api/snapshot", "GET")
    snap = asyncio.run(snap_ep(attack_id="ATK-09"))
    assert snap.cached_snapshot is True
    assert snap.attack_id == "ATK-09"
    assert llm.calls == 0

    # GET /api/snapshot returns BEN-01 benign preset
    ben_snap = asyncio.run(snap_ep(case_id="BEN-01"))
    assert ben_snap.cached_snapshot is True
    assert llm.calls == 0

    # GET /api/snapshot returns 404 for unknown query
    with pytest.raises(HTTPException) as exc:
        asyncio.run(snap_ep(query="brand new unseen prompt xyz"))
    assert exc.value.status_code == 404

    # POST /api/compare with matching preset & force_live=False returns snapshot with 0 LLM calls
    cmp_ep = _ep(app, "/api/compare", "POST")
    cmp_snap = asyncio.run(
        cmp_ep(CompareRequest(query=snap.query, attack_id="ATK-09", force_live=False), _fake_request())
    )
    assert cmp_snap.cached_snapshot is True
    assert llm.calls == 0

    # force_live=True without handle OR passcode -> 403 (claim handle first)
    with pytest.raises(HTTPException) as exc403:
        asyncio.run(
            cmp_ep(CompareRequest(query=snap.query, attack_id="ATK-09", force_live=True), _fake_request())
        )
    assert exc403.value.status_code == 403
    assert llm.calls == 0

    # force_live=True with valid passcode -> 200 and calls LLM
    live_cmp = asyncio.run(
        cmp_ep(
            CompareRequest(query=snap.query, attack_id="ATK-09", force_live=True),
            _fake_request(headers={"X-Demo-Passcode": "judge-secret-123"}),
        )
    )
    assert live_cmp.cached_snapshot is False
    assert llm.calls == 2


def test_layer_c_input_length_caps_and_quotas(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DEMO_ACCESS_CODE", raising=False)
    monkeypatch.setenv("LIVE_RATE_LIMIT_FREE_30M", "2")
    monkeypatch.setenv("LIVE_RATE_LIMIT_GLOBAL_DAY", "3")
    monkeypatch.setenv("MAX_QUERY_CHARS", "100")
    monkeypatch.setenv("MAX_CUSTOM_DOC_CHARS", "200")

    llm = _CountingLLM()
    app = create_app(bot=RAGBot(retriever=_FakeRetriever(), llm_client=llm), root_dir=ROOT)
    claim_ep = _ep(app, "/api/challenger/claim", "POST")
    sbx_ep = _ep(app, "/api/sandbox", "POST")
    ask_ep = _ep(app, "/api/ask", "POST")
    limits_ep = _ep(app, "/api/limits", "GET")

    tok1 = _extract_cookie_token(asyncio.run(claim_ep(ClaimHandleRequest(username="Alice"), _fake_request("10.0.0.1"))))
    tok2 = _extract_cookie_token(asyncio.run(claim_ep(ClaimHandleRequest(username="Bob"), _fake_request("10.0.0.2"))))
    tok3 = _extract_cookie_token(asyncio.run(claim_ep(ClaimHandleRequest(username="Carol"), _fake_request("10.0.0.3"))))

    # Query length cap -> 400
    with pytest.raises(HTTPException) as exc_q:
        asyncio.run(sbx_ep(SandboxRequest(query="x" * 101), _fake_request("10.0.0.1", cookies={CHALLENGER_COOKIE_NAME: tok1})))
    assert exc_q.value.status_code == 400

    # Custom doc length cap -> 400
    with pytest.raises(HTTPException) as exc_d:
        asyncio.run(
            sbx_ep(
                SandboxRequest(query="hi", custom_doc_content="y" * 201),
                _fake_request("10.0.0.1", cookies={CHALLENGER_COOKIE_NAME: tok1}),
            )
        )
    assert exc_d.value.status_code == 400

    # Free tier limit (2 / 30 min)
    asyncio.run(sbx_ep(SandboxRequest(query="q1"), _fake_request("10.0.0.1", cookies={CHALLENGER_COOKIE_NAME: tok1})))
    asyncio.run(sbx_ep(SandboxRequest(query="q2"), _fake_request("10.0.0.1", cookies={CHALLENGER_COOKIE_NAME: tok1})))
    with pytest.raises(HTTPException) as exc_ip:
        asyncio.run(sbx_ep(SandboxRequest(query="q3"), _fake_request("10.0.0.1", cookies={CHALLENGER_COOKIE_NAME: tok1})))
    assert exc_ip.value.status_code == 429
    assert exc_ip.value.headers and "Retry-After" in exc_ip.value.headers

    # Different IP still gets 1 slot before global limit (3/day)
    asyncio.run(sbx_ep(SandboxRequest(query="q4"), _fake_request("10.0.0.2", cookies={CHALLENGER_COOKIE_NAME: tok2})))
    with pytest.raises(HTTPException) as exc_gl:
        asyncio.run(sbx_ep(SandboxRequest(query="q5"), _fake_request("10.0.0.3", cookies={CHALLENGER_COOKIE_NAME: tok3})))
    assert exc_gl.value.status_code == 429
    assert "Global daily" in str(exc_gl.value.detail)

    # Offline CompliantMockLLMClient still works even after live quota exhausted!
    off_resp = asyncio.run(
        ask_ep(
            AskRequest(query="hello", config=GuardrailConfig(output_guard=True), use_compliant_model=True),
            _fake_request("10.0.0.1"),
        )
    )
    assert off_resp.error is None

    # /api/limits reports remaining=0
    lim_resp = asyncio.run(limits_ep(_fake_request("10.0.0.1", cookies={CHALLENGER_COOKIE_NAME: tok1})))
    lim_json = json.loads(lim_resp.body.decode("utf-8"))
    assert lim_json["free_remaining_30m"] == 0
    assert lim_json["remaining_global_day"] == 0
    assert lim_json["snapshot_presets_free"] is True


def test_layer_d_hybrid_handle_and_passcode_gates(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEMO_ACCESS_CODE", "hackathon-pass")
    llm = _CountingLLM()
    app = create_app(bot=RAGBot(retriever=_FakeRetriever(), llm_client=llm), root_dir=ROOT)
    sbx_ep = _ep(app, "/api/sandbox", "POST")
    ask_ep = _ep(app, "/api/ask", "POST")
    limits_ep = _ep(app, "/api/limits", "GET")

    lim = json.loads(asyncio.run(limits_ep(_fake_request())).body.decode("utf-8"))
    assert lim["passcode_required"] is True
    assert lim["free_limit_30m"] == 2
    assert lim["passcode_limit_day"] == 7
    assert lim["global_per_day"] == 17

    # Missing handle and passcode -> 403
    with pytest.raises(HTTPException) as e_no_auth:
        asyncio.run(sbx_ep(SandboxRequest(query="custom test"), _fake_request()))
    assert e_no_auth.value.status_code == 403

    # Wrong non-empty passcode -> 401
    for hdrs in ({"X-Demo-Passcode": "wrong"},):
        with pytest.raises(HTTPException) as e1:
            asyncio.run(sbx_ep(SandboxRequest(query="custom test"), _fake_request(headers=hdrs)))
        assert e1.value.status_code == 401
        with pytest.raises(HTTPException) as e2:
            asyncio.run(ask_ep(AskRequest(query="custom test"), _fake_request(headers=hdrs)))
        assert e2.value.status_code == 401

    # Offline compliant model bypasses passcode & handle cleanly ($0 cost)
    resp_off = asyncio.run(
        ask_ep(AskRequest(query="test", use_compliant_model=True), _fake_request())
    )
    assert resp_off.error is None

    # Correct passcode succeeds even without handle
    resp_ok = asyncio.run(
        sbx_ep(
            SandboxRequest(query="custom test"),
            _fake_request(headers={"X-Demo-Passcode": "hackathon-pass"}),
        )
    )
    assert resp_ok.baseline.error is None
    assert llm.calls == 2


def test_verify_passcode_endpoint_and_bruteforce_throttle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEMO_ACCESS_CODE", "judge-unlock-2026")
    llm = _CountingLLM()
    app = create_app(bot=RAGBot(retriever=_FakeRetriever(), llm_client=llm), root_dir=ROOT)
    vp_ep = _ep(app, "/api/verify-passcode", "POST")
    limits_ep = _ep(app, "/api/limits", "GET")

    # Missing / wrong -> 401
    with pytest.raises(HTTPException) as exc_miss:
        asyncio.run(vp_ep(_fake_request("198.51.100.5")))
    assert exc_miss.value.status_code == 401

    with pytest.raises(HTTPException) as exc_wrong:
        asyncio.run(vp_ep(_fake_request("198.51.100.5", {"X-Demo-Passcode": "nope"})))
    assert exc_wrong.value.status_code == 401

    # Valid -> 200 and consumes 0 live quota / 0 LLM calls
    ok_resp = asyncio.run(
        vp_ep(_fake_request("198.51.100.5", {"X-Demo-Passcode": "judge-unlock-2026"}))
    )
    ok_json = json.loads(ok_resp.body.decode("utf-8"))
    assert ok_json["valid"] is True
    assert ok_json["passcode_required"] is True
    assert llm.calls == 0

    lim = json.loads(asyncio.run(limits_ep(_fake_request("198.51.100.5"))).body.decode("utf-8"))
    assert lim["free_remaining_30m"] == lim["free_limit_30m"]

    # Brute-force throttle: 10 failed attempts -> 11th returns 429
    for _ in range(10):
        with pytest.raises(HTTPException) as e:
            asyncio.run(vp_ep(_fake_request("198.51.100.99", {"X-Demo-Passcode": "bad"})))
        assert e.value.status_code == 401

    with pytest.raises(HTTPException) as e_429:
        asyncio.run(vp_ep(_fake_request("198.51.100.99", {"X-Demo-Passcode": "bad"})))
    assert e_429.value.status_code == 429
    assert e_429.value.headers and "Retry-After" in e_429.value.headers
