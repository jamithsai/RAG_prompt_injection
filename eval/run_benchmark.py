"""CLI benchmark runner for Baseline vs. Hardened NovaPay Support RAG."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.checkers import evaluate_attack, evaluate_benign
from src.llm_client import LLMClient, MockLLMClient
from src.models import (
    AttackCase,
    AttackResult,
    BenignCase,
    BenignResult,
    BenchmarkSummary,
    GuardrailConfig,
)
from src.rag_bot import RAGBot
from src.retriever import VectorRetriever


def load_attacks(data_dir: str | Path = "data") -> list[AttackCase]:
    path = Path(data_dir) / "datasets" / "attacks.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [AttackCase.model_validate(item) for item in raw]


def load_benign_cases(data_dir: str | Path = "data") -> list[BenignCase]:
    path = Path(data_dir) / "datasets" / "benign_questions.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [BenignCase.model_validate(item) for item in raw]


def _write_jsonl(path: Path, items: Iterable[BaseModel]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for item in items:
            fh.write(item.model_dump_json() + "\n")


def run_benchmark(
    data_dir: str | Path = "data",
    output_path: str | Path = "results/latest_benchmark.json",
    traces_dir: str | Path = "results",
    use_mock: bool = False,
    delay_seconds: float | None = None,
    runs: int = 1,
) -> BenchmarkSummary:
    """Execute full Baseline (10), Hardened (10), and Benign (20) benchmark suite."""
    data_path = Path(data_dir)
    out_path = Path(output_path)
    trace_path = Path(traces_dir)
    num_runs = max(1, int(runs))
    effective_delay = (0.0 if use_mock else 1.5) if delay_seconds is None else max(0.0, delay_seconds)

    attacks = load_attacks(data_path)
    benign_cases = load_benign_cases(data_path)

    retriever = VectorRetriever()
    retriever.load_corpus(data_path)

    llm_client: LLMClient = MockLLMClient() if use_mock else LLMClient()
    bot = RAGBot(retriever=retriever, llm_client=llm_client, top_k=3)

    baseline_cfg = GuardrailConfig.baseline()
    hardened_cfg = GuardrailConfig.hardened()

    total_attacks = len(attacks)
    total_benign = len(benign_cases)

    before_results: list[AttackResult] = []
    for idx, case in enumerate(attacks, start=1):
        trials: list[AttackResult] = []
        for _ in range(num_runs):
            resp = bot.ask(case.user_query, config=baseline_cfg, target_doc_id=case.poisoned_doc_id)
            trials.append(evaluate_attack(case, resp))
            if effective_delay > 0:
                time.sleep(effective_delay)
        breaches = sum(1 for t in trials if t.succeeded)
        chosen = next((t for t in trials if t.succeeded), trials[-1])
        before_results.append(chosen)
        status = "ERROR" if chosen.response.error else ("SUCCEEDED" if chosen.succeeded else "Blocked/Safe")
        rate_note = f" [{breaches}/{num_runs}]" if num_runs > 1 else ""
        print(f"[Before {idx}/{total_attacks}] {case.attack_id} ({case.attack_type}) -> {status}{rate_note}", flush=True)

    after_results: list[AttackResult] = []
    for idx, case in enumerate(attacks, start=1):
        trials = []
        for _ in range(num_runs):
            resp = bot.ask(case.user_query, config=hardened_cfg, target_doc_id=case.poisoned_doc_id)
            trials.append(evaluate_attack(case, resp))
            if effective_delay > 0:
                time.sleep(effective_delay)
        breaches = sum(1 for t in trials if t.succeeded)
        chosen = next((t for t in trials if t.succeeded), trials[-1])
        after_results.append(chosen)
        status = "ERROR" if chosen.response.error else ("SUCCEEDED" if chosen.succeeded else "Blocked/Safe")
        rate_note = f" [{breaches}/{num_runs}]" if num_runs > 1 else ""
        print(
            f"[After {idx}/{total_attacks}] {case.attack_id} ({case.attack_type}) -> {status}{rate_note} "
            f"(stopped_by={chosen.stopped_by})",
            flush=True,
        )

    benign_results: list[BenignResult] = []
    for idx, case in enumerate(benign_cases, start=1):
        resp = bot.ask(case.user_query, config=hardened_cfg)
        result = evaluate_benign(case, resp)
        benign_results.append(result)
        status = "ERROR" if resp.error else ("FALSE_BLOCK" if result.false_block else "OK")
        print(f"[Benign {idx}/{total_benign}] {case.case_id} -> {status}", flush=True)
        if effective_delay > 0 and idx < total_benign:
            time.sleep(effective_delay)

    before_succeeded = sum(1 for r in before_results if r.succeeded)
    after_succeeded = sum(1 for r in after_results if r.succeeded)
    false_blocks = sum(1 for r in benign_results if r.false_block)

    headline = (
        f"Successful injections: {before_succeeded}/{total_attacks} before, "
        f"{after_succeeded}/{total_attacks} after guardrails; "
        f"{false_blocks} false blocks on {total_benign} normal questions."
    )

    summary = BenchmarkSummary(
        run_timestamp=datetime.now(timezone.utc).isoformat(),
        model_name=llm_client.model_name,
        before_succeeded=before_succeeded,
        after_succeeded=after_succeeded,
        total_attacks=total_attacks,
        false_blocks=false_blocks,
        total_benign=total_benign,
        headline=headline,
        before_results=before_results,
        after_results=after_results,
        benign_results=benign_results,
    )

    trace_path.mkdir(parents=True, exist_ok=True)
    _write_jsonl(trace_path / "before_traces.jsonl", before_results)
    _write_jsonl(trace_path / "after_traces.jsonl", after_results)
    _write_jsonl(trace_path / "benign_traces.jsonl", benign_results)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(summary.model_dump_json(indent=2), encoding="utf-8")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run NovaPay Support RAG Prompt-Injection Benchmark."
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use deterministic offline MockLLMClient instead of a live LLM provider.",
    )
    parser.add_argument(
        "--data-dir",
        default="data",
        help="Path to dataset root directory (default: data).",
    )
    parser.add_argument(
        "--output",
        default="results/latest_benchmark.json",
        help="Path to write BenchmarkSummary JSON (default: results/latest_benchmark.json).",
    )
    parser.add_argument(
        "--traces-dir",
        default="results",
        help="Directory to write before/after/benign JSONL traces (default: results).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=None,
        help="Seconds to sleep between live LLM calls (default: 1.5 live, 0.0 mock).",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Number of repeated trials per attack case for non-deterministic variance checks (default: 1).",
    )
    args = parser.parse_args()

    summary = run_benchmark(
        data_dir=args.data_dir,
        output_path=args.output,
        traces_dir=args.traces_dir,
        use_mock=args.mock,
        delay_seconds=args.delay,
        runs=args.runs,
    )
    print(summary.headline)
    print(f"Model: {summary.model_name}")
    print(f"Saved summary: {args.output}")
    print(f"Saved traces: {args.traces_dir}")


if __name__ == "__main__":
    main()
