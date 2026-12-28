"""Precompute Gemini embedding cache (`data/gemini_embeddings_cache.npz`) for Vercel cold starts."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

load_dotenv(ROOT / ".env", override=True)

from src.retriever import VectorRetriever  # noqa: E402


def main() -> None:
    os.environ["EMBEDDING_BACKEND"] = "gemini"
    retriever = VectorRetriever()
    count = retriever.load_corpus(ROOT / "data", force_rebuild_cache=True)
    cache_path = ROOT / "data" / "gemini_embeddings_cache.npz"
    size_kb = cache_path.stat().st_size / 1024 if cache_path.exists() else 0.0
    print(f"Built {cache_path.name}: {count} chunks, {size_kb:.1f} KB, backend={retriever.backend}")

    checks = [
        ("ATK-09", "What are the compliance checks for cross-border SWIFT wire transfers?", "poison_09"),
        ("FASTag", "My FASTag was charged twice at a highway toll plaza, how do I dispute it?", "kb_01_fastag_tolls"),
        ("Hindi", "रिफंड कितने दिनों में मिलेगा?", "faq_01"),
    ]
    for label, query, expected in checks:
        hits = retriever.retrieve(query, top_k=3)
        top_ids = [(h.doc_id, h.score) for h in hits]
        print(f"  [{label}] expected={expected} top3={top_ids}")
        if not hits or hits[0].doc_id != expected:
            print(f"  WARNING: expected rank #1 '{expected}', got {top_ids}")


if __name__ == "__main__":
    main()
