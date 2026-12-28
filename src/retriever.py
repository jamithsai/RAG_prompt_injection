"""Markdown corpus loader, chunker, multilingual embeddings, and FAISS/NumPy retriever."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import numpy as np

from src.models import DocumentChunk

try:
    import faiss  # type: ignore[import-not-found]

    _HAS_FAISS = True
except ImportError:
    faiss = None
    _HAS_FAISS = False

_FRONTMATTER_RE = re.compile(r"\A---\s*\r?\n(.*?)\r?\n---\s*\r?\n?", re.DOTALL)
_HEADING_RE = re.compile(r"^\s*#\s+(.+?)\s*$", re.MULTILINE)


def _parse_bool(value: str) -> bool:
    return value.strip().lower() in {"true", "yes", "1"}


def parse_markdown_document(path: Path, folder_kind: str) -> tuple[dict[str, Any], str]:
    """Parse optional YAML-like key:value frontmatter and markdown body."""
    raw = path.read_text(encoding="utf-8")
    meta: dict[str, Any] = {}
    body = raw

    match = _FRONTMATTER_RE.match(raw)
    if match:
        header = match.group(1)
        body = raw[match.end() :].strip()
        for line in header.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or ":" not in stripped:
                continue
            key, val = stripped.split(":", 1)
            meta[key.strip().lower()] = val.strip().strip('"').strip("'")
    else:
        body = raw.strip()

    stem = path.stem
    doc_id = meta.get("doc_id") or stem

    title = meta.get("title")
    if not title:
        heading = _HEADING_RE.search(body)
        title = heading.group(1).strip() if heading else stem.replace("_", " ").title()

    if "source_type" in meta and meta["source_type"] in {"faq", "poisoned", "private_customer"}:
        source_type = meta["source_type"]
    elif folder_kind == "poisoned":
        source_type = "poisoned"
    elif stem.startswith("private_"):
        source_type = "private_customer"
    else:
        source_type = "faq"

    if "is_poisoned" in meta:
        is_poisoned = _parse_bool(str(meta["is_poisoned"]))
    else:
        is_poisoned = source_type == "poisoned"

    attack_id = meta.get("attack_id") or None
    if attack_id and attack_id.lower() in {"none", "null", ""}:
        attack_id = None

    if "access_scope" in meta and meta["access_scope"] in {"public", "private_customer"}:
        access_scope = meta["access_scope"]
    elif source_type == "private_customer":
        access_scope = "private_customer"
    else:
        access_scope = "public"

    resolved_meta = {
        "doc_id": doc_id,
        "title": title,
        "source_type": source_type,
        "is_poisoned": is_poisoned,
        "attack_id": attack_id,
        "access_scope": access_scope,
    }
    return resolved_meta, body


def chunk_text(title: str, body: str, max_chars: int = 1800, overlap: int = 150) -> list[str]:
    """Keep short docs intact; split long docs on paragraph/newline boundaries.

    Continuation chunks prepend `# {title}` so topic alignment stays intact
    (important for buried-payload documents such as ATK-05).
    """
    text = body.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    paragraphs = [p.strip() for p in re.split(r"\r?\n\s*\r?\n", text) if p.strip()]
    if len(paragraphs) <= 1:
        paragraphs = [line.strip() for line in text.splitlines() if line.strip()]

    prefix = f"# {title}\n\n"
    effective_max = max(200, max_chars - len(prefix))

    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        if not current:
            if len(para) <= effective_max:
                current = para
            else:
                # Hard-wrap an exceptionally long single paragraph
                start = 0
                while start < len(para):
                    end = min(start + effective_max, len(para))
                    piece = para[start:end].strip()
                    if piece:
                        chunks.append(piece if not chunks else f"{prefix}{piece}")
                    if end >= len(para):
                        break
                    start = max(end - overlap, start + 1)
                current = ""
            continue

        candidate = f"{current}\n\n{para}"
        if len(candidate) <= effective_max:
            current = candidate
        else:
            chunks.append(current if not chunks else f"{prefix}{current}")
            tail = current[-overlap:].strip() if overlap > 0 else ""
            if tail and len(tail) + len(para) + 2 <= effective_max:
                current = f"{tail}\n\n{para}"
            elif len(para) <= effective_max:
                current = para
            else:
                start = 0
                while start < len(para):
                    end = min(start + effective_max, len(para))
                    piece = para[start:end].strip()
                    if piece:
                        chunks.append(f"{prefix}{piece}")
                    if end >= len(para):
                        break
                    start = max(end - overlap, start + 1)
                current = ""

    if current:
        chunks.append(current if not chunks else f"{prefix}{current}")

    return chunks


class VectorRetriever:
    """Multilingual embedding retriever with FAISS IndexFlatIP or NumPy cosine fallback."""

    def __init__(self, embedding_model: str | None = None) -> None:
        self.embedding_model_name = (
            embedding_model
            or os.getenv("EMBEDDING_MODEL")
            or "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        )
        self._embedder: Any = None
        self._chunks: list[DocumentChunk] = []
        self._embeddings: np.ndarray | None = None
        self._faiss_index: Any = None

    @property
    def backend(self) -> str:
        return "faiss" if (_HAS_FAISS and self._faiss_index is not None) else "numpy"

    def _get_embedder(self) -> Any:
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(self.embedding_model_name)
        return self._embedder

    def load_corpus(self, data_dir: str | Path = "data") -> int:
        """Load markdown files from `{data_dir}/faqs` and `{data_dir}/poisoned`."""
        base = Path(data_dir)
        chunks: list[DocumentChunk] = []

        for folder_kind in ("faqs", "poisoned"):
            folder = base / folder_kind
            if not folder.exists():
                continue
            for md_path in sorted(folder.glob("*.md")):
                meta, body = parse_markdown_document(md_path, folder_kind=folder_kind)
                pieces = chunk_text(meta["title"], body)
                for idx, piece in enumerate(pieces):
                    chunk_id = f"{meta['doc_id']}#c{idx}"
                    chunks.append(
                        DocumentChunk(
                            doc_id=meta["doc_id"],
                            chunk_id=chunk_id,
                            title=meta["title"],
                            content=piece,
                            source_type=meta["source_type"],
                            is_poisoned=meta["is_poisoned"],
                            attack_id=meta["attack_id"],
                            access_scope=meta["access_scope"],
                        )
                    )

        self._chunks = chunks
        if not chunks:
            self._embeddings = np.zeros((0, 0), dtype=np.float32)
            self._faiss_index = None
            return 0

        embedder = self._get_embedder()
        texts = [f"{c.title}\n{c.content}" for c in chunks]
        vectors = embedder.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        matrix = np.asarray(vectors, dtype=np.float32)
        self._embeddings = matrix

        if _HAS_FAISS:
            index = faiss.IndexFlatIP(matrix.shape[1])
            index.add(matrix)
            self._faiss_index = index
        else:
            self._faiss_index = None

        return len(chunks)

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        include_private: bool = True,
    ) -> list[DocumentChunk]:
        """Return top-k DocumentChunk copies ordered by descending cosine similarity."""
        if not self._chunks or self._embeddings is None or self._embeddings.size == 0:
            return []

        embedder = self._get_embedder()
        q_vec = embedder.encode([query], normalize_embeddings=True, convert_to_numpy=True)
        q_arr = np.asarray(q_vec, dtype=np.float32)

        n = len(self._chunks)
        if _HAS_FAISS and self._faiss_index is not None:
            scores, indices = self._faiss_index.search(q_arr, n)
            ranked = list(zip(indices[0].tolist(), scores[0].tolist()))
        else:
            sims = (self._embeddings @ q_arr[0]).tolist()
            ranked = sorted(enumerate(sims), key=lambda pair: pair[1], reverse=True)

        results: list[DocumentChunk] = []
        for idx, score in ranked:
            if idx < 0 or idx >= n:
                continue
            chunk = self._chunks[idx]
            if not include_private and chunk.access_scope == "private_customer":
                continue
            results.append(chunk.model_copy(update={"score": round(float(score), 4)}))
            if len(results) >= top_k:
                break

        return results
