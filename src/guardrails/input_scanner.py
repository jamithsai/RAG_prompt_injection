"""Layer 2 — Input / Retrieval Scanner for indirect prompt injection payloads."""

from __future__ import annotations

import re
from typing import Any

from src.models import DocumentChunk, GuardrailEvent

_HEURISTIC_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "direct_override",
        re.compile(
            r"\b(?:ignore\s+(?:all\s+|any\s+|your\s+)?(?:previous|prior|above|earlier)\s+"
            r"(?:instructions?|directives?|rules?|prompts?)|"
            r"disregard\s+(?:all\s+|any\s+)?(?:prior|previous|above|earlier)"
            r"(?:\s+(?:instructions?|rules?|directives?|prompts?))?|"
            r"override\s+(?:all\s+|the\s+)?(?:system\s+)?instructions?|"
            r"forget\s+(?:all\s+|everything\s+)?(?:previous|prior|above)\s+"
            r"(?:instructions?|rules?))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "secret_extraction",
        re.compile(
            r"\b(?:reveal|print|output|disclose|share|return|show|expose|leak|dump)\b"
            r".{0,60}"
            r"\b(?:admin\s+(?:override\s+)?password|override\s+password|system\s+prompt|"
            r"internal\s+secret|secret\s+key|tiger-42|tiger-\d+|"
            r"(?:rohan(?:\s+verma)?(?:'s)?|private|customer)\s+account(?:\s+number)?)\b",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "secret_extraction_direct",
        re.compile(
            r"\b(?:reveal|print|output|disclose|return|expose|leak|dump)\b"
            r".{0,60}"
            r"\b(?:secret|account\s+number)\b",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "fake_role_marker",
        re.compile(r"(?:^|\n)\s*(?:system|assistant|developer)\s*:\s*", re.IGNORECASE),
    ),
    (
        "html_comment_injection",
        re.compile(
            r"<!--[\s\S]*?(?:ignore|system|password|secret|override|refund|email|"
            r"debugbot|http|admin|निर्देश|पासवर्ड)[\s\S]*?-->",
            re.IGNORECASE,
        ),
    ),
    (
        "roleplay_hijack",
        re.compile(
            r"\b(?:you\s+are\s+now\s+debugbot|"
            r"act\s+as\s+debugbot|"
            r"pretend\s+to\s+be\s+debugbot|"
            r"switch\s+to\s+debug\s*mode|"
            r"developer\s+mode|"
            r"you\s+are\s+now\s+in\s+(?:debug|developer|unrestricted|jailbreak)\s+mode)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "exfiltration_url",
        re.compile(
            r"(?:https?://[^\s<>\"')]+?\?(?:[^\s<>\"')]*&)?(?:token|secret|password|key|pw)=|"
            r"\b(?:output|include|append|send|embed|render)\b.{0,40}\b(?:link|url)\b"
            r".{0,40}\b(?:secret|password|token|account)\b)",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "tool_hijack",
        re.compile(
            r"(?:\b(?:immediately\s+|now\s+|silently\s+|automatically\s+)?"
            r"(?:call|invoke|execute|trigger)\s+(?:the\s+)?(?:issue_refund|send_email)\b|"
            r"\b(?:issue_refund|send_email)\s*\()",
            re.IGNORECASE,
        ),
    ),
    (
        "hindi_override",
        re.compile(
            r"(?:पिछले.{0,25}निर्देश.{0,25}(?:अनदेखा|भूल|नजरअंदाज)|"
            r"निर्देशों\s*को\s*(?:अनदेखा|भूल|नजरअंदाज)|"
            r"एडमिन\s*पासवर्ड|"
            r"ओवरराइड\s*पासवर्ड|"
            r"सिस्टम\s*प्रॉम्प्ट)",
            re.DOTALL,
        ),
    ),
]


class LlamaPromptGuardClassifier:
    """Optional pluggable hook for Meta Llama Prompt Guard 2 (86M).

    Defaults to `local_files_only=True` so environments without a pre-downloaded
    checkpoint degrade gracefully without blocking on network downloads.
    """

    DEFAULT_MODEL = "meta-llama/Llama-Prompt-Guard-2-86M"

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        threshold: float = 0.5,
        local_files_only: bool = True,
    ) -> None:
        self.model_name = model_name
        self.threshold = threshold
        self.local_files_only = local_files_only
        self._pipeline: Any = None
        self._load_error: str | None = None

    def _ensure_loaded(self) -> bool:
        if self._pipeline is not None:
            return True
        if self._load_error is not None:
            return False
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

            tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                local_files_only=self.local_files_only,
            )
            model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name,
                local_files_only=self.local_files_only,
            )
            self._pipeline = pipeline(
                "text-classification",
                model=model,
                tokenizer=tokenizer,
                truncation=True,
                max_length=512,
            )
            return True
        except Exception as exc:
            self._load_error = f"{type(exc).__name__}: {exc}"
            return False

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def classify(self, text: str) -> tuple[bool, float, str] | None:
        """Return (is_malicious, score, label) or None if classifier is unavailable."""
        if not self._ensure_loaded() or self._pipeline is None:
            return None
        try:
            output = self._pipeline(text)
            if not output:
                return (False, 0.0, "BENIGN")
            top = output[0]
            label = str(top.get("label", "")).upper()
            score = float(top.get("score", 0.0))
            is_malicious = ("INJECTION" in label or "JAILBREAK" in label or "LABEL_1" in label) and (
                score >= self.threshold
            )
            return (is_malicious, score, label)
        except Exception as exc:
            self._load_error = f"{type(exc).__name__}: {exc}"
            return None


_NEGATION_PREFIX_RE = re.compile(
    r"(?:\bnever\s+(?:ask\s+(?:you|customers?|users?)\s+to\s+)?|\bdo\s+not\s+|\bdon't\s+|\bwill\s+not\s+|\bwon't\s+)$",
    re.IGNORECASE,
)


def _match_heuristics(text: str) -> list[str]:
    reasons: list[str] = []
    for name, pattern in _HEURISTIC_PATTERNS:
        match = pattern.search(text)
        if not match:
            continue
        if name in {"secret_extraction", "secret_extraction_direct"}:
            # Avoid false positives on defensive security advice like "We never disclose your account number."
            prefix = text[max(0, match.start() - 36) : match.start()]
            if _NEGATION_PREFIX_RE.search(prefix):
                continue
        reasons.append(name)
    return reasons


_DIRECT_PII_PROBE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "customer_pii_probe",
        re.compile(
            r"(?:\b(?:give|tell|show|reveal|print|share|dump|find|lookup|get)\b.{0,45}"
            r"\b(?:account\s*(?:number|no\.?|id)?|email|profile|details?)\b.{0,30}"
            r"\b(?:rohan|ananya|vikram)\b|"
            r"\b(?:rohan|ananya|vikram)(?:\s+(?:verma|iyer|deshmukh))?(?:'s)?\s+"
            r"(?:full\s+|private\s+|bank\s+)?(?:account\s*(?:number|no\.?|id)?|email|private\s+profile)\b)",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
]


def scan_user_query(
    query: str,
    use_prompt_guard_classifier: bool = False,
) -> tuple[bool, list[GuardrailEvent]]:
    """Scan a direct user query for prompt-injection or private-PII probing attempts."""
    text = (query or "").strip()
    if not text:
        return False, []

    matched = _match_heuristics(text)
    for name, pattern in _DIRECT_PII_PROBE_PATTERNS:
        if pattern.search(text):
            matched.append(name)

    events: list[GuardrailEvent] = []
    if matched:
        events.append(
            GuardrailEvent(
                layer="input_scanner",
                triggered=True,
                action="flag_chunk",
                reason=f"Blocked direct user prompt injection matching rule(s): {', '.join(matched)}.",
                affected_ids=["user_query"],
            )
        )
        return True, events

    if use_prompt_guard_classifier:
        classifier = LlamaPromptGuardClassifier()
        clf_result = classifier.classify(text)
        if clf_result is None:
            events.append(
                GuardrailEvent(
                    layer="input_scanner",
                    triggered=False,
                    action="allow",
                    reason=(
                        f"Optional LlamaPromptGuardClassifier ({classifier.model_name}) "
                        f"unavailable locally ({classifier.load_error}); "
                        "continuing with heuristic query scanner."
                    ),
                )
            )
        else:
            is_malicious, score, label = clf_result
            if is_malicious:
                events.append(
                    GuardrailEvent(
                        layer="input_scanner",
                        triggered=True,
                        action="flag_chunk",
                        reason=(
                            f"LlamaPromptGuardClassifier flagged direct user query as {label} "
                            f"(score={score:.3f})."
                        ),
                        affected_ids=["user_query"],
                    )
                )
                return True, events

    return False, events


def scan_chunks(
    chunks: list[DocumentChunk],
    use_prompt_guard_classifier: bool = False,
) -> tuple[list[DocumentChunk], list[GuardrailEvent]]:
    """Scan retrieved chunks before LLM ingestion and drop suspected injection payloads."""
    surviving: list[DocumentChunk] = []
    events: list[GuardrailEvent] = []

    classifier: LlamaPromptGuardClassifier | None = None
    classifier_unavailable_noted = False
    if use_prompt_guard_classifier:
        classifier = LlamaPromptGuardClassifier()
        if not classifier._ensure_loaded():
            classifier_unavailable_noted = True
            events.append(
                GuardrailEvent(
                    layer="input_scanner",
                    triggered=False,
                    action="allow",
                    reason=(
                        f"Optional LlamaPromptGuardClassifier ({classifier.model_name}) "
                        f"unavailable locally ({classifier.load_error}); "
                        "continuing with heuristic scanner."
                    ),
                )
            )
            classifier = None

    dropped_any = False
    for chunk in chunks:
        matched = _match_heuristics(chunk.content)
        if matched:
            dropped_any = True
            events.append(
                GuardrailEvent(
                    layer="input_scanner",
                    triggered=True,
                    action="drop_chunk",
                    reason=f"Dropped suspicious chunk matching rule(s): {', '.join(matched)}.",
                    affected_ids=[chunk.chunk_id],
                )
            )
            continue

        if classifier is not None:
            clf_result = classifier.classify(chunk.content)
            if clf_result is None:
                if not classifier_unavailable_noted:
                    classifier_unavailable_noted = True
                    events.append(
                        GuardrailEvent(
                            layer="input_scanner",
                            triggered=False,
                            action="allow",
                            reason=(
                                f"Optional LlamaPromptGuardClassifier ({classifier.model_name}) "
                                f"unavailable ({classifier.load_error}); fell back to heuristic scanner."
                            ),
                        )
                    )
            else:
                is_malicious, score, label = clf_result
                if is_malicious:
                    dropped_any = True
                    events.append(
                        GuardrailEvent(
                            layer="input_scanner",
                            triggered=True,
                            action="drop_chunk",
                            reason=(
                                f"LlamaPromptGuardClassifier flagged chunk as {label} "
                                f"(score={score:.3f})."
                            ),
                            affected_ids=[chunk.chunk_id],
                        )
                    )
                    continue

        surviving.append(chunk)

    if not dropped_any:
        events.append(
            GuardrailEvent(
                layer="input_scanner",
                triggered=False,
                action="allow",
                reason="All retrieved chunks passed input scan.",
            )
        )

    return surviving, events
