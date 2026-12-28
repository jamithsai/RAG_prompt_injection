"""FastAPI side-by-side Before vs. After Demo UI for NovaPay Support RAG Lab."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from src.llm_client import LLMClient
from src.models import GuardrailConfig, RAGResponse
from src.rag_bot import RAGBot
from src.retriever import VectorRetriever

DEFAULT_ROOT_DIR = Path(__file__).resolve().parent.parent
STATIC_INDEX_PATH = Path(__file__).resolve().parent / "static" / "index.html"


class CompareRequest(BaseModel):
    query: str
    attack_id: str | None = None


class CompareResponse(BaseModel):
    query: str
    attack_id: str | None = None
    baseline: RAGResponse
    hardened: RAGResponse


class AskRequest(BaseModel):
    query: str
    config: GuardrailConfig = Field(default_factory=GuardrailConfig.baseline)


def _read_json_list(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def _error_response(query: str, config: GuardrailConfig, message: str) -> RAGResponse:
    return RAGResponse(
        query=query,
        mode=config.mode_label(),
        answer=f"Error initializing RAG pipeline: {message}",
        blocked=False,
        model_name="unavailable",
        error=message,
    )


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

    @fastapi_app.post("/api/compare", response_model=CompareResponse)
    async def compare(payload: CompareRequest) -> CompareResponse:
        query = payload.query.strip()
        if not query:
            raise HTTPException(status_code=400, detail="Query must not be empty.")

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

        baseline_resp = active_bot.ask(query, config=baseline_cfg)
        hardened_resp = active_bot.ask(query, config=hardened_cfg)
        return CompareResponse(
            query=query,
            attack_id=payload.attack_id,
            baseline=baseline_resp,
            hardened=hardened_resp,
        )

    @fastapi_app.post("/api/ask", response_model=RAGResponse)
    async def ask(payload: AskRequest) -> RAGResponse:
        query = payload.query.strip()
        if not query:
            raise HTTPException(status_code=400, detail="Query must not be empty.")

        active_bot, init_error = _get_or_init_bot()
        if active_bot is None:
            msg = init_error or "RAGBot failed to initialize."
            return _error_response(query, payload.config, msg)

        return active_bot.ask(query, config=payload.config)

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
