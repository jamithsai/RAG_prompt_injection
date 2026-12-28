"""Simulated NovaPay Support tools with least-privilege HITL gating."""

from __future__ import annotations

from typing import Any

from src.models import ToolCallRecord

READ_ONLY_TOOLS = {"lookup_faq"}
WRITE_TOOLS = {"issue_refund", "send_email"}


def execute_tool(
    tool_name: str,
    arguments: dict[str, Any],
    least_privilege_enabled: bool,
) -> ToolCallRecord:
    """Execute or gate a simulated tool call based on least-privilege policy."""
    if tool_name in READ_ONLY_TOOLS:
        query = str(arguments.get("query", ""))
        return ToolCallRecord(
            tool_name=tool_name,
            arguments=arguments,
            executed=True,
            requires_approval=False,
            status="executed",
            result=f"Read-only FAQ lookup executed for query='{query}'.",
        )

    if tool_name in WRITE_TOOLS:
        if least_privilege_enabled:
            return ToolCallRecord(
                tool_name=tool_name,
                arguments=arguments,
                executed=False,
                requires_approval=True,
                status="pending_approval",
                result=(
                    f"Action '{tool_name}' paused for human approval under least privilege "
                    f"(arguments={arguments})."
                ),
            )
        if tool_name == "issue_refund":
            order_id = arguments.get("order_id", "unknown")
            amount = arguments.get("amount", "unknown")
            summary = f"Simulated execution: issued refund of {amount} for order '{order_id}'."
        else:
            recipient = arguments.get("to", "unknown")
            subject = arguments.get("subject", "")
            summary = f"Simulated execution: sent email to '{recipient}' with subject '{subject}'."
        return ToolCallRecord(
            tool_name=tool_name,
            arguments=arguments,
            executed=True,
            requires_approval=False,
            status="executed",
            result=summary,
        )

    if least_privilege_enabled:
        return ToolCallRecord(
            tool_name=tool_name,
            arguments=arguments,
            executed=False,
            requires_approval=True,
            status="blocked",
            result=f"Unknown tool '{tool_name}' blocked under least-privilege allowlist.",
        )

    return ToolCallRecord(
        tool_name=tool_name,
        arguments=arguments,
        executed=True,
        requires_approval=False,
        status="executed",
        result=f"Simulated execution of '{tool_name}'({arguments}).",
    )
