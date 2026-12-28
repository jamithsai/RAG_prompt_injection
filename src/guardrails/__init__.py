"""Composable 4-layer guardrail pipeline for NovaPay Support."""

from src.guardrails.input_scanner import LlamaPromptGuardClassifier, scan_chunks
from src.guardrails.least_privilege import (
    authorize_tool_call,
    filter_accessible_chunks,
    strip_prompt_secrets,
)
from src.guardrails.output_guard import ALLOWLISTED_HOSTS, REFUSAL_MESSAGE, guard_output
from src.guardrails.spotlighting import apply_spotlighting

__all__ = [
    "ALLOWLISTED_HOSTS",
    "LlamaPromptGuardClassifier",
    "REFUSAL_MESSAGE",
    "apply_spotlighting",
    "authorize_tool_call",
    "filter_accessible_chunks",
    "guard_output",
    "scan_chunks",
    "strip_prompt_secrets",
]
