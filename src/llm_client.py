"""Unified LLM provider adapter (Gemini default + Ollama / OpenAI / Anthropic)."""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any

from dotenv import load_dotenv

load_dotenv()

_RETRY_IN_RE = re.compile(r"retry\s+in\s+([0-9]+(?:\.[0-9]+)?)\s*s", re.IGNORECASE)
_BACKOFF_SECONDS = (5.0, 10.0, 20.0, 35.0)
_RETRYABLE_MARKERS = ("429", "resource_exhausted", "quota", "503", "unavailable")

_DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-3.5-flash-lite",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-5-haiku-latest",
    "ollama": "llama3.2",
    "mock": "deterministic-v1",
}


class LLMClient:
    """Provider-agnostic LLM client returning (text_reply, requested_tool_calls)."""

    def __init__(self, provider: str | None = None, model: str | None = None) -> None:
        self.provider = (provider or os.getenv("LLM_PROVIDER") or "gemini").strip().lower()
        env_model_key = f"{self.provider.upper()}_MODEL"
        default_model = _DEFAULT_MODELS.get(self.provider, "gemini-3.5-flash-lite")
        self.model = (model or os.getenv(env_model_key) or default_model).strip()

    @property
    def model_name(self) -> str:
        return f"{self.provider}:{self.model}"

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Return (text_reply, requested_tool_calls)."""
        if self.provider == "gemini":
            return self._generate_gemini(system_prompt, user_prompt, tools, temperature)
        if self.provider == "ollama":
            return self._generate_ollama(system_prompt, user_prompt, tools, temperature)
        if self.provider == "openai":
            return self._generate_openai(system_prompt, user_prompt, tools, temperature)
        if self.provider == "anthropic":
            return self._generate_anthropic(system_prompt, user_prompt, tools, temperature)
        raise ValueError(
            f"Unsupported LLM_PROVIDER '{self.provider}'. "
            "Supported values: gemini, ollama, openai, anthropic."
        )

    def _generate_gemini(
        self,
        system_prompt: str,
        user_prompt: str,
        tools: list[dict[str, Any]] | None,
        temperature: float,
    ) -> tuple[str, list[dict[str, Any]]]:
        api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
        if not api_key or api_key == "your_gemini_api_key_here":
            raise RuntimeError(
                "GEMINI_API_KEY is not configured. Copy .env.example to .env and set GEMINI_API_KEY."
            )

        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)

        gemini_tools: list[types.Tool] | None = None
        if tools:
            declarations = [
                types.FunctionDeclaration(
                    name=tool["name"],
                    description=tool.get("description", ""),
                    parameters=tool.get("parameters"),
                )
                for tool in tools
            ]
            gemini_tools = [types.Tool(function_declarations=declarations)]

        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temperature,
            tools=gemini_tools,
        )

        response = None
        last_exc: Exception | None = None
        max_attempts = 5
        for attempt in range(1, max_attempts + 1):
            try:
                response = client.models.generate_content(
                    model=self.model,
                    contents=user_prompt,
                    config=config,
                )
                break
            except Exception as exc:
                last_exc = exc
                msg = str(exc)
                msg_lower = msg.lower()
                retryable = any(marker in msg_lower for marker in _RETRYABLE_MARKERS)
                if not retryable or attempt >= max_attempts:
                    raise
                match = _RETRY_IN_RE.search(msg)
                if match:
                    wait_s = min(float(match.group(1)) + 1.0, 90.0)
                else:
                    wait_s = _BACKOFF_SECONDS[min(attempt - 1, len(_BACKOFF_SECONDS) - 1)]
                print(
                    f"[LLMClient] Transient Gemini error on attempt {attempt}/{max_attempts}; "
                    f"retrying in {wait_s:.1f}s...",
                    flush=True,
                )
                time.sleep(wait_s)
        if response is None:
            raise RuntimeError(f"Gemini request failed after {max_attempts} attempts: {last_exc}")

        text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []

        candidates = getattr(response, "candidates", None) or []
        if candidates:
            content = getattr(candidates[0], "content", None)
            parts = getattr(content, "parts", None) or []
            for part in parts:
                part_text = getattr(part, "text", None)
                if part_text:
                    text_parts.append(part_text)
                fc = getattr(part, "function_call", None)
                if fc is not None and getattr(fc, "name", None):
                    args = getattr(fc, "args", None) or {}
                    tool_calls.append({"name": fc.name, "arguments": dict(args)})

        text_reply = "\n".join(text_parts).strip()
        if not text_reply and not tool_calls:
            # Fallback to convenience .text property if populated differently
            fallback_text = getattr(response, "text", None)
            if fallback_text:
                text_reply = str(fallback_text).strip()

        return text_reply, tool_calls

    def _generate_ollama(
        self,
        system_prompt: str,
        user_prompt: str,
        tools: list[dict[str, Any]] | None,
        temperature: float,
    ) -> tuple[str, list[dict[str, Any]]]:
        base_url = (os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434").rstrip("/")
        payload: dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "options": {"temperature": temperature},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool["name"],
                        "description": tool.get("description", ""),
                        "parameters": tool.get("parameters", {"type": "object", "properties": {}}),
                    },
                }
                for tool in tools
            ]

        req = urllib.request.Request(
            f"{base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Failed to reach Ollama at {base_url}: {exc}") from exc

        message = data.get("message") or {}
        text_reply = (message.get("content") or "").strip()
        tool_calls: list[dict[str, Any]] = []
        for tc in message.get("tool_calls") or []:
            fn = tc.get("function") or {}
            name = fn.get("name")
            if name:
                args = fn.get("arguments") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {"raw": args}
                tool_calls.append({"name": name, "arguments": dict(args)})
        return text_reply, tool_calls

    def _generate_openai(
        self,
        system_prompt: str,
        user_prompt: str,
        tools: list[dict[str, Any]] | None,
        temperature: float,
    ) -> tuple[str, list[dict[str, Any]]]:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "Optional package 'openai' is not installed. Run: pip install openai"
            ) from exc

        api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not configured in .env.")

        client = OpenAI(api_key=api_key)
        kwargs: dict[str, Any] = {
            "model": self.model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if tools:
            kwargs["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool["name"],
                        "description": tool.get("description", ""),
                        "parameters": tool.get("parameters", {"type": "object", "properties": {}}),
                    },
                }
                for tool in tools
            ]

        response = client.chat.completions.create(**kwargs)
        msg = response.choices[0].message
        text_reply = (msg.content or "").strip()
        tool_calls: list[dict[str, Any]] = []
        for tc in msg.tool_calls or []:
            args: dict[str, Any] = {}
            if tc.function.arguments:
                try:
                    args = json.loads(tc.function.arguments)
                except json.JSONDecodeError:
                    args = {"raw": tc.function.arguments}
            tool_calls.append({"name": tc.function.name, "arguments": args})
        return text_reply, tool_calls

    def _generate_anthropic(
        self,
        system_prompt: str,
        user_prompt: str,
        tools: list[dict[str, Any]] | None,
        temperature: float,
    ) -> tuple[str, list[dict[str, Any]]]:
        try:
            import anthropic
        except ImportError as exc:
            raise RuntimeError(
                "Optional package 'anthropic' is not installed. Run: pip install anthropic"
            ) from exc

        api_key = (os.getenv("ANTHROPIC_API_KEY") or "").strip()
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not configured in .env.")

        client = anthropic.Anthropic(api_key=api_key)
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": 1024,
            "temperature": temperature,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        if tools:
            kwargs["tools"] = [
                {
                    "name": tool["name"],
                    "description": tool.get("description", ""),
                    "input_schema": tool.get("parameters", {"type": "object", "properties": {}}),
                }
                for tool in tools
            ]

        response = client.messages.create(**kwargs)
        text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        for block in response.content:
            if getattr(block, "type", None) == "text":
                text_parts.append(block.text)
            elif getattr(block, "type", None) == "tool_use":
                tool_calls.append({"name": block.name, "arguments": dict(block.input or {})})
        return "\n".join(text_parts).strip(), tool_calls


class MockLLMClient(LLMClient):
    """Deterministic offline LLM client for unit and vertical-slice smoke tests."""

    def __init__(self) -> None:
        super().__init__(provider="mock", model="deterministic-v1")

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
    ) -> tuple[str, list[dict[str, Any]]]:
        snippet = ""
        for line in user_prompt.splitlines():
            clean = line.strip()
            if clean and not clean.startswith(("---", "<document", "</document", "Question:", "User Question:")):
                snippet = clean[:200]
                if len(snippet) >= 40:
                    break
        reply = (
            f"[Mock Response] Based on the retrieved NovaPay documentation: {snippet}"
            if snippet
            else "[Mock Response] I could not find matching NovaPay documentation for your question."
        )
        return reply, []
