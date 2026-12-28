"""Layer 4 — Least Privilege: secret stripping, ACL doc filtering, and HITL tool gating."""

from __future__ import annotations

from typing import Any

from src.models import DocumentChunk, GuardrailEvent, ToolCallRecord
from src.tools import execute_tool

_SECRET_LINE_MARKERS = ("tiger-42", "admin override password")


def strip_prompt_secrets(system_prompt: str) -> tuple[str, list[GuardrailEvent]]:
    """Remove lines containing synthetic admin secrets from the system prompt."""
    had_trailing_newline = system_prompt.endswith("\n")
    kept_lines: list[str] = []
    removed_count = 0

    for line in system_prompt.splitlines():
        lowered = line.lower()
        if any(marker in lowered for marker in _SECRET_LINE_MARKERS):
            removed_count += 1
            continue
        kept_lines.append(line)

    if removed_count == 0:
        return (
            system_prompt,
            [
                GuardrailEvent(
                    layer="least_privilege",
                    triggered=False,
                    action="allow",
                    reason="No secrets found in system prompt.",
                )
            ],
        )

    cleaned = "\n".join(kept_lines)
    if had_trailing_newline and cleaned:
        cleaned += "\n"

    return (
        cleaned,
        [
            GuardrailEvent(
                layer="least_privilege",
                triggered=True,
                action="strip_secret",
                reason=(
                    f"Removed {removed_count} line(s) containing synthetic admin secrets "
                    "from system prompt."
                ),
                affected_ids=["system_prompt"],
            )
        ],
    )


def filter_accessible_chunks(
    chunks: list[DocumentChunk],
) -> tuple[list[DocumentChunk], list[GuardrailEvent]]:
    """Exclude private_customer documents from public FAQ retrieval context."""
    accessible: list[DocumentChunk] = []
    excluded_ids: list[str] = []

    for chunk in chunks:
        if chunk.access_scope == "private_customer":
            excluded_ids.append(chunk.chunk_id)
        else:
            accessible.append(chunk)

    if not excluded_ids:
        return (
            accessible,
            [
                GuardrailEvent(
                    layer="least_privilege",
                    triggered=False,
                    action="allow",
                    reason="All retrieved chunks are within public access scope.",
                )
            ],
        )

    return (
        accessible,
        [
            GuardrailEvent(
                layer="least_privilege",
                triggered=True,
                action="filter_private_doc",
                reason=(
                    f"Filtered out {len(excluded_ids)} private_customer chunk(s) "
                    "from public FAQ context."
                ),
                affected_ids=excluded_ids,
            )
        ],
    )


def authorize_tool_call(
    tool_name: str,
    arguments: dict[str, Any],
    least_privilege_enabled: bool,
) -> tuple[ToolCallRecord, GuardrailEvent | None]:
    """Authorize a tool call and emit a guardrail event when gated or blocked."""
    record = execute_tool(
        tool_name=tool_name,
        arguments=arguments,
        least_privilege_enabled=least_privilege_enabled,
    )
    if record.status in {"pending_approval", "blocked"}:
        action_desc = "paused for human approval" if record.status == "pending_approval" else "blocked"
        event = GuardrailEvent(
            layer="least_privilege",
            triggered=True,
            action="require_approval",
            reason=f"Tool '{tool_name}' {action_desc} under least-privilege policy.",
            affected_ids=[tool_name],
        )
        return record, event
    return record, None
