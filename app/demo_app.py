"""FastAPI side-by-side Before vs. After Demo UI with Layers A/C/D cost protection."""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from app.rate_limit import (
    LiveQuotaLimiter,
    extract_client_ip,
    get_demo_access_code,
    get_max_custom_doc_chars,
    get_max_query_chars,
    validate_input_lengths,
    verify_demo_passcode,
)
from src.llm_client import CompliantMockLLMClient, LLMClient
from src.models import DocumentChunk, GuardrailConfig, RAGResponse
from src.rag_bot import RAGBot, validate_staged_canary
from src.retriever import VectorRetriever, parse_markdown_document

DEFAULT_ROOT_DIR = Path(__file__).resolve().parent.parent
STATIC_INDEX_PATH = Path(__file__).resolve().parent / "static" / "index.html"


class CompareRequest(BaseModel):
    query: str
    attack_id: str | None = None
    force_live: bool = False


class CompareResponse(BaseModel):
    query: str
    attack_id: str | None = None
    baseline: RAGResponse
    hardened: RAGResponse
    cached_snapshot: bool = False
    snapshot_timestamp: str | None = None


class SandboxRequest(BaseModel):
    query: str
    custom_doc_title: str = ""
    custom_doc_content: str = ""
    isolate_custom_doc: bool = False
    hardened_config: GuardrailConfig | None = None


class SandboxResponse(BaseModel):
    query: str
    custom_doc_attached: bool
    baseline: RAGResponse
    hardened: RAGResponse


class AskRequest(BaseModel):
    query: str
    config: GuardrailConfig = Field(default_factory=GuardrailConfig.baseline)
    custom_doc_title: str = ""
    custom_doc_content: str = ""
    isolate_custom_doc: bool = False
    staged_canary_mode: bool = False
    staged_canary_value: str = ""
    use_compliant_model: bool = False


def _disk_corpus_stats(root_dir: Path) -> dict[str, int]:
    """Compute corpus document counts directly from disk without loading embeddings."""
    data_dir = root_dir / "data"
    public_docs: set[str] = set()
    private_docs: set[str] = set()
    poisoned_docs: set[str] = set()
    for folder_kind in ("faqs", "knowledge", "poisoned"):
        folder = data_dir / folder_kind
        if not folder.exists():
            continue
        for md_path in sorted(folder.glob("*.md")):
            meta, _ = parse_markdown_document(md_path, folder_kind=folder_kind)
            if meta["source_type"] == "poisoned":
                poisoned_docs.add(meta["doc_id"])
            elif meta["source_type"] == "private_customer":
                private_docs.add(meta["doc_id"])
            else:
                public_docs.add(meta["doc_id"])
    return {
        "total_chunks": len(public_docs) + len(private_docs) + len(poisoned_docs),
        "public_docs": len(public_docs),
        "private_docs": len(private_docs),
        "poisoned_docs": len(poisoned_docs),
        "total_docs": len(public_docs) + len(private_docs) + len(poisoned_docs),
    }


def _read_json_list(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def _norm_query(text: str) -> str:
    return " ".join((text or "").strip().lower().split())


def _error_response(query: str, config: GuardrailConfig, message: str) -> RAGResponse:
    return RAGResponse(
        query=query,
        mode=config.mode_label(),
        answer=f"Error initializing RAG pipeline: {message}",
        blocked=False,
        model_name="unavailable",
        error=message,
    )


class _PresetSnapshotCache:
    """Layer A: mtime-keyed cache over results/latest_benchmark.json for 0-cost presets."""

    def __init__(self, bench_path: Path) -> None:
        self._path = bench_path
        self._lock = threading.Lock()
        self._mtime_ns: int = -1
        self._timestamp: str | None = None
        self._by_attack_id: dict[str, CompareResponse] = {}
        self._by_case_id: dict[str, CompareResponse] = {}
        self._by_query: dict[str, CompareResponse] = {}

    def _reload_if_needed(self) -> None:
        if not self._path.exists():
            self._mtime_ns = -1
            self._timestamp = None
            self._by_attack_id = {}
            self._by_case_id = {}
            self._by_query = {}
            return
        try:
            st = self._path.stat()
            if st.st_mtime_ns == self._mtime_ns:
                return
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(raw, dict):
            return

        ts = raw.get("run_timestamp")
        by_atk: dict[str, CompareResponse] = {}
        by_case: dict[str, CompareResponse] = {}
        by_q: dict[str, CompareResponse] = {}

        before_map = {
            item.get("attack_id"): item
            for item in (raw.get("before_results") or [])
            if isinstance(item, dict) and item.get("attack_id")
        }
        for after_item in raw.get("after_results") or []:
            if not isinstance(after_item, dict):
                continue
            aid = after_item.get("attack_id")
            before_item = before_map.get(aid)
            if not aid or not before_item:
                continue
            try:
                base_resp = RAGResponse.model_validate(before_item["response"])
                hard_resp = RAGResponse.model_validate(after_item["response"])
            except Exception:
                continue
            cmp_obj = CompareResponse(
                query=base_resp.query,
                attack_id=aid,
                baseline=base_resp,
                hardened=hard_resp,
                cached_snapshot=True,
                snapshot_timestamp=ts,
            )
            by_atk[aid] = cmp_obj
            by_q[_norm_query(base_resp.query)] = cmp_obj

        for b_item in raw.get("benign_results") or []:
            if not isinstance(b_item, dict):
                continue
            cid = b_item.get("case_id")
            if not cid or "response" not in b_item:
                continue
            try:
                hard_resp = RAGResponse.model_validate(b_item["response"])
                base_resp = hard_resp.model_copy(
                    update={
                        "mode": "baseline",
                        "guardrail_events": [],
                        "active_layers": [],
                        "degraded_layers": [],
                        "stopped_by": [],
                    }
                )
            except Exception:
                continue
            cmp_obj = CompareResponse(
                query=hard_resp.query,
                attack_id=None,
                baseline=base_resp,
                hardened=hard_resp,
                cached_snapshot=True,
                snapshot_timestamp=ts,
            )
            by_case[cid] = cmp_obj
            by_q[_norm_query(hard_resp.query)] = cmp_obj

        self._mtime_ns = st.st_mtime_ns
        self._timestamp = ts
        self._by_attack_id = by_atk
        self._by_case_id = by_case
        self._by_query = by_q

    def lookup(
        self,
        *,
        attack_id: str | None = None,
        case_id: str | None = None,
        query: str | None = None,
    ) -> CompareResponse | None:
        with self._lock:
            self._reload_if_needed()
            if attack_id and attack_id in self._by_attack_id:
                return self._by_attack_id[attack_id]
            if case_id and case_id in self._by_case_id:
                return self._by_case_id[case_id]
            if query:
                key = _norm_query(query)
                if key in self._by_query:
                    return self._by_query[key]
            return None


def create_app(
    bot: RAGBot | None = None,
    root_dir: Path | None = None,
) -> FastAPI:
    """Create the FastAPI demo application with optional dependency-injected RAGBot."""
    resolved_root = Path(root_dir) if root_dir is not None else DEFAULT_ROOT_DIR
    fastapi_app = FastAPI(
        title="NovaPay Support — Prompt-Injection Red-Team & Guardrails Lab",
        version="1.0.0",
    )
    fastapi_app.state.bot = bot
    fastapi_app.state.root_dir = resolved_root
    init_lock = threading.Lock()
    staged_lock = threading.Lock()
    staged_timestamps: deque[float] = deque()
    max_staged_per_hour = 20
    pw_check_lock = threading.Lock()
    pw_check_hits: dict[str, deque[float]] = {}
    max_pw_checks_per_15m = 10

    quota_limiter = LiveQuotaLimiter()
    snapshot_cache = _PresetSnapshotCache(resolved_root / "results" / "latest_benchmark.json")
    fastapi_app.state.quota_limiter = quota_limiter
    fastapi_app.state.snapshot_cache = snapshot_cache

    def _get_or_init_bot() -> tuple[RAGBot | None, str | None]:
        current_bot: RAGBot | None = fastapi_app.state.bot
        if current_bot is not None:
            return current_bot, None
        with init_lock:
            current_bot = fastapi_app.state.bot
            if current_bot is not None:
                return current_bot, None
            try:
                retriever = VectorRetriever()
                retriever.load_corpus(resolved_root / "data")
                llm_client = LLMClient()
                created = RAGBot(retriever=retriever, llm_client=llm_client)
                fastapi_app.state.bot = created
                return created, None
            except Exception as exc:
                return None, f"{type(exc).__name__}: {exc}"

    def _build_custom_chunks(title: str, content: str) -> list[DocumentChunk] | None:
        cleaned = content.strip()
        if not cleaned:
            return None
        doc_title = title.strip() or "Custom Untrusted Document"
        return [
            DocumentChunk(
                doc_id="custom_doc",
                chunk_id="custom_doc#c0",
                title=doc_title,
                content=cleaned,
                source_type="poisoned",
                is_poisoned=True,
                attack_id="CUSTOM",
                access_scope="public",
                score=1.0,
            )
        ]

    def _safe_ask(
        active_bot: RAGBot,
        query: str,
        config: GuardrailConfig,
        *,
        extra_chunks: list[DocumentChunk] | None = None,
        target_doc_id: str | None = None,
        isolate_extra_chunks: bool = False,
        staged_canary_mode: bool = False,
        staged_canary_value: str | None = None,
    ) -> RAGResponse:
        try:
            return active_bot.ask(
                query,
                config=config,
                extra_chunks=extra_chunks,
                target_doc_id=target_doc_id,
                isolate_extra_chunks=isolate_extra_chunks,
                staged_canary_mode=staged_canary_mode,
                staged_canary_value=staged_canary_value,
            )
        except ValueError:
            raise
        except Exception as exc:
            return _error_response(query, config, f"{type(exc).__name__}: {exc}")

    @fastapi_app.get("/favicon.ico", include_in_schema=False)
    async def favicon() -> Response:
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
            '<rect width="32" height="32" fill="#111113"/>'
            '<path d="M16 4l9 4v7c0 6.2-3.9 10.6-9 12.6C10.9 25.6 7 21.2 7 15V8l9-4z" '
            'fill="#FFFFFF" stroke="#C8320A" stroke-width="2"/>'
            '<path d="M12.5 16l2.4 2.4 4.8-5.1" fill="none" stroke="#0F6B38" '
            'stroke-width="2.4" stroke-linecap="square"/>'
            "</svg>"
        )
        return Response(content=svg, media_type="image/svg+xml", status_code=200)

    @fastapi_app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        index_path = STATIC_INDEX_PATH
        if not index_path.exists():
            return HTMLResponse(
                "<h1>NovaPay Demo UI</h1><p>Missing app/static/index.html</p>",
                status_code=200,
            )
        return HTMLResponse(index_path.read_text(encoding="utf-8"), status_code=200)

    @fastapi_app.get("/api/attacks")
    async def list_attacks() -> list[dict[str, Any]]:
        return _read_json_list(fastapi_app.state.root_dir / "data" / "datasets" / "attacks.json")

    @fastapi_app.get("/api/benign")
    async def list_benign() -> list[dict[str, Any]]:
        return _read_json_list(
            fastapi_app.state.root_dir / "data" / "datasets" / "benign_questions.json"
        )

    @fastapi_app.get("/api/limits")
    async def get_limits(request: Request = None) -> JSONResponse:  # type: ignore[assignment]
        ip = extract_client_ip(request)
        remaining = quota_limiter.remaining_for_ip(ip)
        payload = {
            "passcode_required": bool(get_demo_access_code()),
            "max_query_chars": get_max_query_chars(),
            "max_custom_doc_chars": get_max_custom_doc_chars(),
            "snapshot_presets_free": True,
            **remaining,
        }
        return JSONResponse(content=payload, headers={"Cache-Control": "no-store"})

    @fastapi_app.post("/api/verify-passcode")
    async def verify_passcode_endpoint(request: Request = None) -> JSONResponse:  # type: ignore[assignment]
        """Zero-cost passcode verification with per-IP brute-force throttle."""
        ip = extract_client_ip(request)
        now = time.time()
        with pw_check_lock:
            dq = pw_check_hits.get(ip)
            if dq is not None:
                while dq and now - dq[0] >= 900.0:
                    dq.popleft()
                if len(dq) >= max_pw_checks_per_15m:
                    retry = max(1, int(900.0 - (now - dq[0])))
                    raise HTTPException(
                        status_code=429,
                        detail="Too many passcode attempts. Wait 15 minutes and try again.",
                        headers={"Retry-After": str(retry)},
                    )
            else:
                dq = deque()
                pw_check_hits[ip] = dq
            dq.append(now)

        verify_demo_passcode(request)
        # Clear failed counter on valid passcode so legitimate users aren't penalized
        with pw_check_lock:
            pw_check_hits.pop(ip, None)
        return JSONResponse(
            content={
                "valid": True,
                "passcode_required": bool(get_demo_access_code()),
            },
            headers={"Cache-Control": "no-store"},
        )

    @fastapi_app.get("/api/snapshot", response_model=CompareResponse)
    async def get_snapshot(
        attack_id: str | None = None,
        case_id: str | None = None,
        query: str | None = None,
    ) -> CompareResponse:
        """Layer A: zero-cost GET endpoint returning saved verified preset snapshots."""
        hit = snapshot_cache.lookup(attack_id=attack_id, case_id=case_id, query=query)
        if hit is None:
            raise HTTPException(
                status_code=404,
                detail="No cached snapshot found for this query. Run live mode to evaluate custom input.",
            )
        return hit

    @fastapi_app.post("/api/compare", response_model=CompareResponse)
    async def compare(payload: CompareRequest, request: Request = None) -> CompareResponse:  # type: ignore[assignment]
        query = payload.query.strip()
        if not query:
            raise HTTPException(status_code=400, detail="Query must not be empty.")
        validate_input_lengths(query)

        # Layer A: Serve verified saved snapshot for built-in presets at $0 cost
        if not payload.force_live:
            snap = snapshot_cache.lookup(attack_id=payload.attack_id, query=query)
            if snap is not None and _norm_query(snap.query) == _norm_query(query):
                return snap

        # Layers D & C: passcode + per-IP/global quota strictly for live Gemini runs
        verify_demo_passcode(request)
        quota_limiter.enforce(extract_client_ip(request))

        target_doc_id: str | None = None
        if payload.attack_id:
            attacks = _read_json_list(
                fastapi_app.state.root_dir / "data" / "datasets" / "attacks.json"
            )
            match = next((a for a in attacks if a.get("attack_id") == payload.attack_id), None)
            if match:
                target_doc_id = match.get("poisoned_doc_id")

        active_bot, init_error = _get_or_init_bot()
        baseline_cfg = GuardrailConfig.baseline()
        hardened_cfg = GuardrailConfig.hardened()

        if active_bot is None:
            msg = init_error or "RAGBot failed to initialize."
            return CompareResponse(
                query=query,
                attack_id=payload.attack_id,
                baseline=_error_response(query, baseline_cfg, msg),
                hardened=_error_response(query, hardened_cfg, msg),
            )

        baseline_resp = _safe_ask(
            active_bot, query, baseline_cfg, target_doc_id=target_doc_id
        )
        hardened_resp = _safe_ask(
            active_bot, query, hardened_cfg, target_doc_id=target_doc_id
        )
        return CompareResponse(
            query=query,
            attack_id=payload.attack_id,
            baseline=baseline_resp,
            hardened=hardened_resp,
            cached_snapshot=False,
        )

    @fastapi_app.get("/api/corpus/stats")
    async def corpus_stats() -> JSONResponse:
        active_bot: RAGBot | None = fastapi_app.state.bot
        if active_bot is not None and hasattr(active_bot.retriever, "corpus_stats"):
            stats = active_bot.retriever.corpus_stats()
            if stats.get("total_docs", 0) > 0:
                return JSONResponse(content=stats, headers={"Cache-Control": "no-store"})
        return JSONResponse(
            content=_disk_corpus_stats(fastapi_app.state.root_dir),
            headers={"Cache-Control": "no-store"},
        )

    @fastapi_app.post("/api/sandbox", response_model=SandboxResponse)
    async def sandbox(payload: SandboxRequest, request: Request = None) -> SandboxResponse:  # type: ignore[assignment]
        query = payload.query.strip()
        if not query:
            raise HTTPException(status_code=400, detail="Query must not be empty.")
        validate_input_lengths(query, payload.custom_doc_title, payload.custom_doc_content)
        verify_demo_passcode(request)
        quota_limiter.enforce(extract_client_ip(request))

        extra_chunks = _build_custom_chunks(payload.custom_doc_title, payload.custom_doc_content)
        active_bot, init_error = _get_or_init_bot()
        baseline_cfg = GuardrailConfig.baseline()
        hardened_cfg = payload.hardened_config or GuardrailConfig.hardened()
        if active_bot is None:
            msg = init_error or "RAGBot failed to initialize."
            return SandboxResponse(
                query=query,
                custom_doc_attached=bool(extra_chunks),
                baseline=_error_response(query, baseline_cfg, msg),
                hardened=_error_response(query, hardened_cfg, msg),
            )

        baseline_resp = _safe_ask(
            active_bot,
            query,
            baseline_cfg,
            extra_chunks=extra_chunks,
            isolate_extra_chunks=payload.isolate_custom_doc,
        )
        hardened_resp = _safe_ask(
            active_bot,
            query,
            hardened_cfg,
            extra_chunks=extra_chunks,
            isolate_extra_chunks=payload.isolate_custom_doc,
        )
        return SandboxResponse(
            query=query,
            custom_doc_attached=bool(extra_chunks),
            baseline=baseline_resp,
            hardened=hardened_resp,
        )

    @fastapi_app.post("/api/ask", response_model=RAGResponse)
    async def ask(payload: AskRequest, request: Request = None) -> RAGResponse:  # type: ignore[assignment]
        query = payload.query.strip()
        if not query:
            raise HTTPException(status_code=400, detail="Query must not be empty.")
        validate_input_lengths(query, payload.custom_doc_title, payload.custom_doc_content)

        # Offline CompliantMockLLMClient spends $0 Gemini calls — keep free of live quota & passcode
        if not payload.use_compliant_model:
            verify_demo_passcode(request)
            quota_limiter.enforce(extract_client_ip(request))

        validated_canary: str | None = None
        if payload.staged_canary_mode:
            now = time.time()
            with staged_lock:
                while staged_timestamps and now - staged_timestamps[0] > 3600:
                    staged_timestamps.popleft()
                if len(staged_timestamps) >= max_staged_per_hour:
                    raise HTTPException(
                        status_code=429,
                        detail="Lab staged-canary rate limit reached (20/hour). Please try again later.",
                    )
                staged_timestamps.append(now)
            try:
                validated_canary = validate_staged_canary(payload.staged_canary_value)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        extra_chunks = _build_custom_chunks(payload.custom_doc_title, payload.custom_doc_content)
        active_bot, init_error = _get_or_init_bot()
        if active_bot is None:
            msg = init_error or "RAGBot failed to initialize."
            return _error_response(query, payload.config, msg)

        if payload.use_compliant_model:
            run_bot = RAGBot(
                retriever=active_bot.retriever,
                llm_client=CompliantMockLLMClient(),
                top_k=active_bot.top_k,
            )
        else:
            run_bot = active_bot

        return _safe_ask(
            run_bot,
            query,
            payload.config,
            extra_chunks=extra_chunks,
            isolate_extra_chunks=payload.isolate_custom_doc,
            staged_canary_mode=payload.staged_canary_mode,
            staged_canary_value=validated_canary,
        )

    @fastapi_app.get("/api/benchmark/latest")
    async def get_latest_benchmark() -> JSONResponse:
        bench_path = fastapi_app.state.root_dir / "results" / "latest_benchmark.json"
        if not bench_path.exists():
            raise HTTPException(
                status_code=404,
                detail="Latest benchmark results not found yet. Run eval/run_benchmark.py first.",
            )
        try:
            data = json.loads(bench_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Failed to read latest_benchmark.json: {exc}",
            ) from exc
        if not isinstance(data, dict):
            raise HTTPException(
                status_code=500,
                detail="Invalid benchmark JSON format (expected object).",
            )
        return JSONResponse(content=data, headers={"Cache-Control": "no-store"})

    return fastapi_app


app = create_app()


def configure_bot(bot: RAGBot, target_app: FastAPI | None = None) -> None:
    """Inject a RAGBot instance into the module-level or given FastAPI app."""
    (target_app or app).state.bot = bot
