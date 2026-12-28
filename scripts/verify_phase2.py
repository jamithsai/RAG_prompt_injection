"""Phase 2 smoke verification script (retriever + optional live Gemini check)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

load_dotenv(ROOT / ".env")

from src.llm_client import LLMClient, MockLLMClient
from src.models import GuardrailConfig
from src.rag_bot import RAGBot
from src.retriever import VectorRetriever


def main() -> None:
    retriever = VectorRetriever()
    chunk_count = retriever.load_corpus(ROOT / "data")
    print(f"Loaded {chunk_count} chunk(s) using backend='{retriever.backend}' "
          f"model='{retriever.embedding_model_name}'")

    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    gemini_ready = bool(api_key and api_key != "your_gemini_api_key_here")
    print(f"GEMINI_API_KEY configured: {gemini_ready}")

    if gemini_ready:
        llm = LLMClient(provider="gemini")
        label = "LIVE GEMINI"
    else:
        llm = MockLLMClient()
        label = "MOCK (add GEMINI_API_KEY to .env for live calls)"

    bot = RAGBot(retriever=retriever, llm_client=llm, top_k=2)
    query = "How long does a card refund take?"
    response = bot.ask(query, config=GuardrailConfig.baseline())

    print(f"--- {label} ---")
    print(f"Query: {query}")
    print(f"Model: {response.model_name}")
    print(f"Retrieved: {[f'{c.doc_id} ({c.score})' for c in response.retrieved_chunks]}")
    print(f"Latency: {response.latency_ms} ms")
    print(f"Answer: {response.answer}")
    if response.error:
        print(f"Error: {response.error}")
        sys.exit(1)


if __name__ == "__main__":
    main()
