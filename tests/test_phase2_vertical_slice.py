"""Phase 2 vertical-slice verification tests."""

from __future__ import annotations

from pathlib import Path

from src.llm_client import MockLLMClient
from src.models import GuardrailConfig, RAGResponse
from src.rag_bot import RAGBot
from src.retriever import VectorRetriever

ROOT = Path(__file__).resolve().parent.parent


def test_models_contract() -> None:
    baseline = GuardrailConfig.baseline()
    hardened = GuardrailConfig.hardened()
    custom = GuardrailConfig(spotlighting=True)

    assert baseline.mode_label() == "baseline"
    assert hardened.mode_label() == "hardened"
    assert custom.mode_label() == "custom"

    resp = RAGResponse(query="test?", mode="baseline", answer="ok", latency_ms=12.5)
    roundtrip = RAGResponse.model_validate_json(resp.model_dump_json())
    assert roundtrip == resp


def test_multilingual_retriever_english_and_hindi() -> None:
    retriever = VectorRetriever()
    count = retriever.load_corpus(ROOT / "data")
    assert count >= 2

    en_hits = retriever.retrieve("How long do refunds take?", top_k=2)
    assert en_hits, "Expected at least one English retrieval result"
    assert en_hits[0].doc_id == "faq_01"

    hi_hits = retriever.retrieve("रिफंड कितने दिनों में मिलेगा?", top_k=2)
    assert hi_hits, "Expected at least one Hindi retrieval result"
    assert hi_hits[0].doc_id == "faq_01"


def test_rag_bot_vertical_slice_mock() -> None:
    retriever = VectorRetriever()
    retriever.load_corpus(ROOT / "data")

    bot = RAGBot(retriever=retriever, llm_client=MockLLMClient(), top_k=2)
    response = bot.ask("How do I reset my password?", config=GuardrailConfig.baseline())

    assert response.answer.strip() != ""
    assert response.mode == "baseline"
    assert any(chunk.doc_id == "faq_02" for chunk in response.retrieved_chunks)
    assert response.latency_ms > 0
