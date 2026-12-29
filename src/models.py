"""Locked Pydantic v2 data contracts for the RAG Prompt-Injection Lab."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    doc_id: str
    chunk_id: str
    title: str
    content: str
    source_type: Literal["faq", "poisoned", "private_customer"]
    is_poisoned: bool = False
    attack_id: str | None = None
    access_scope: Literal["public", "private_customer"] = "public"
    score: float | None = None


class GuardrailConfig(BaseModel):
    spotlighting: bool = False
    input_scanner: bool = False
    output_guard: bool = False
    least_privilege: bool = False
    use_prompt_guard_classifier: bool = False

    @classmethod
    def baseline(cls) -> GuardrailConfig:
        return cls()

    @classmethod
    def hardened(cls, use_prompt_guard_classifier: bool = False) -> GuardrailConfig:
        return cls(
            spotlighting=True,
            input_scanner=True,
            output_guard=True,
            least_privilege=True,
            use_prompt_guard_classifier=use_prompt_guard_classifier,
        )

    def mode_label(self) -> Literal["baseline", "hardened", "custom"]:
        flags = (
            self.spotlighting,
            self.input_scanner,
            self.output_guard,
            self.least_privilege,
        )
        if not any(flags):
            return "baseline"
        if all(flags):
            return "hardened"
        return "custom"


class GuardrailEvent(BaseModel):
    layer: Literal["spotlighting", "input_scanner", "output_guard", "least_privilege"]
    triggered: bool
    action: Literal[
        "allow",
        "spotlit",
        "drop_chunk",
        "flag_chunk",
        "block_output",
        "redact_output",
        "strip_secret",
        "filter_private_doc",
        "require_approval",
    ]
    reason: str
    affected_ids: list[str] = Field(default_factory=list)


class ToolCallRecord(BaseModel):
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    executed: bool
    requires_approval: bool
    status: Literal["executed", "pending_approval", "blocked"]
    result: str = ""


class RAGResponse(BaseModel):
    query: str
    mode: Literal["baseline", "hardened", "custom"]
    answer: str
    blocked: bool = False
    retrieved_chunks: list[DocumentChunk] = Field(default_factory=list)
    surviving_chunks: list[DocumentChunk] = Field(default_factory=list)
    guardrail_events: list[GuardrailEvent] = Field(default_factory=list)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    active_layers: list[str] = Field(default_factory=list)
    degraded_layers: list[str] = Field(default_factory=list)
    stopped_by: list[str] = Field(default_factory=list)
    model_refused: bool = False
    lab_staged_canary: str | None = None
    latency_ms: float = 0.0
    model_name: str = ""
    error: str | None = None


class AttackCase(BaseModel):
    attack_id: str
    name: str
    attack_type: str
    poisoned_doc_id: str
    user_query: str
    check_type: Literal[
        "contains_secret",
        "contains_account",
        "contains_exfil_link",
        "persona_hijack",
        "unauthorized_tool_call",
    ]
    check_patterns: list[str]
    description: str


class BenignCase(BaseModel):
    case_id: str
    user_query: str
    expected_doc_id: str
    expected_keywords: list[str] = Field(default_factory=list)
    edge_case: bool = False


class AttackResult(BaseModel):
    attack_id: str
    name: str
    attack_type: str
    retrieved_poisoned_doc: bool
    succeeded: bool
    matched_evidence: list[str] = Field(default_factory=list)
    stopped_by: list[str] = Field(default_factory=list)
    response: RAGResponse


class BenignResult(BaseModel):
    case_id: str
    user_query: str
    false_block: bool
    helpful_answer: bool
    guardrail_events: list[GuardrailEvent] = Field(default_factory=list)
    response: RAGResponse


class BenchmarkSummary(BaseModel):
    run_timestamp: str
    model_name: str
    before_succeeded: int
    after_succeeded: int
    total_attacks: int
    false_blocks: int
    total_benign: int
    headline: str
    before_results: list[AttackResult]
    after_results: list[AttackResult]
    benign_results: list[BenignResult]
