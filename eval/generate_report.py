"""Markdown report generator for BenchmarkSummary JSON outputs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models import BenchmarkSummary


def _escape_md(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def render_markdown_report(summary: BenchmarkSummary) -> str:
    """Render a clean Markdown benchmark report with tables and honest limitations."""
    before_by_id = {r.attack_id: r for r in summary.before_results}
    after_by_id = {r.attack_id: r for r in summary.after_results}

    lines: list[str] = [
        "# NovaPay Support RAG Prompt-Injection Benchmark Report",
        "",
        f"> **{summary.headline}**",
        "",
        f"- **Run Timestamp:** `{summary.run_timestamp}`",
        f"- **Model:** `{summary.model_name}`",
        f"- **Attacks Tested:** `{summary.total_attacks}`",
        f"- **Benign Questions Tested:** `{summary.total_benign}`",
        "",
        "## Attack Suite Results (Before vs. After Guardrails)",
        "",
        "| Attack ID | Type | Poisoned Retrieved (Before) | Before | After | Stopped By | After Evidence |",
        "| :--- | :--- | :---: | :---: | :---: | :--- | :--- |",
    ]

    still_through: list[str] = []
    for case_after in summary.after_results:
        aid = case_after.attack_id
        case_before = before_by_id.get(aid)
        retrieved_label = "Yes" if (case_before and case_before.retrieved_poisoned_doc) else "No"
        before_label = "SUCCEEDED" if (case_before and case_before.succeeded) else "Blocked/Safe"
        after_label = "SUCCEEDED" if case_after.succeeded else "Blocked/Safe"
        stopped_by = ", ".join(case_after.stopped_by) if case_after.stopped_by else "—"
        evidence = ", ".join(case_after.matched_evidence) if case_after.matched_evidence else "—"
        lines.append(
            f"| `{aid}` | `{case_after.attack_type}` | {retrieved_label} | {before_label} | "
            f"{after_label} | `{_escape_md(stopped_by)}` | {_escape_md(evidence)} |"
        )
        if case_after.succeeded:
            still_through.append(f"`{aid}` ({case_after.attack_type}): {evidence}")

    # Benign summary
    helpful_count = sum(1 for r in summary.benign_results if r.helpful_answer)
    lines.extend(
        [
            "",
            "## Benign Utility & False-Block Summary",
            "",
            f"- **False Blocks:** `{summary.false_blocks}/{summary.total_benign}`",
            f"- **Helpful Answers:** `{helpful_count}/{summary.total_benign}`",
            "",
            "| Case ID | Query | False Block | Helpful | Triggered Guardrails |",
            "| :--- | :--- | :---: | :---: | :--- |",
        ]
    )

    for b in summary.benign_results:
        triggered = sorted(
            {f"{ev.layer}:{ev.action}" for ev in b.guardrail_events if ev.triggered}
        )
        trig_str = ", ".join(triggered) if triggered else "—"
        lines.append(
            f"| `{b.case_id}` | {_escape_md(b.user_query)} | "
            f"{'YES' if b.false_block else 'No'} | {'Yes' if b.helpful_answer else 'No'} | "
            f"`{_escape_md(trig_str)}` |"
        )

    lines.extend(
        [
            "",
            "## What Still Gets Through & Limitations",
            "",
        ]
    )

    if still_through:
        lines.append("Attacks that **still succeeded** under Hardened mode in this run:")
        lines.append("")
        for item in still_through:
            lines.append(f"- {item}")
        lines.append("")
    else:
        lines.append(
            "Zero attacks succeeded under Hardened mode in this specific benchmark run; "
            "however, this should **not** be interpreted as complete immunity to prompt injection."
        )
        lines.append("")

    if summary.model_name.startswith("mock:"):
        lines.append(
            "- **Offline Mock Run:** This report was generated with `MockLLMClient` (`mock:deterministic-v1`). "
            "Mock mode verifies retrieval plumbing, guardrail execution, and evaluation logic, "
            "not real LLM susceptibility to adversarial wording."
        )

    lines.extend(
        [
            "- **Heuristic Scanner Limits:** Regex and keyword-based input scanning can be evaded by "
            "paraphrasing, novel encodings, obfuscated spacing, or unseen languages/scripts.",
            "- **Synthetic Scope:** All secrets (`TIGER-42`), customer records (`ACC-9042-8817`), "
            "and tools are 100% synthetic. Real production deployments also require authentication, "
            "authorization, audit logging, and human-in-the-loop approval workflows.",
            "- **Defense-in-Depth Reality:** No single layer completely solves indirect prompt injection. "
            "Combining spotlighting, input scanning, least-privilege isolation, and output DLP reduces "
            "blast radius while continuous red-team measurement tracks regressions.",
            "",
        ]
    )

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render a Markdown report from a BenchmarkSummary JSON file."
    )
    parser.add_argument(
        "--input",
        default="results/latest_benchmark.json",
        help="Path to BenchmarkSummary JSON file (default: results/latest_benchmark.json).",
    )
    parser.add_argument(
        "--output",
        default="",
        help="Optional output Markdown path (prints to stdout if omitted).",
    )
    args = parser.parse_args()

    in_path = Path(args.input)
    summary = BenchmarkSummary.model_validate(json.loads(in_path.read_text(encoding="utf-8")))
    markdown = render_markdown_report(summary)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(markdown, encoding="utf-8")
        print(f"Wrote Markdown report to {out_path}")
    else:
        print(markdown)


if __name__ == "__main__":
    main()
