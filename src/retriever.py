"""Markdown corpus loader, chunker, multilingual embeddings, and FAISS/NumPy retriever."""

from __future__ import annotations

import hashlib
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


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return arr / norms


def _lexical_embed(texts: list[str], dim: int = 1024) -> np.ndarray:
    """Zero-dependency hashed word+char-trigram embedding fallback."""
    matrix = np.zeros((len(texts), dim), dtype=np.float32)
    for row_idx, text in enumerate(texts):
        lower = text.lower()
        tokens = re.findall(r"[\w\u0900-\u097f]+", lower)
        features: list[str] = list(tokens)
        for tok in tokens:
            if len(tok) >= 3:
                for i in range(len(tok) - 2):
                    features.append(f"#{tok[i:i+3]}")
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=4).digest()
            bucket = int.from_bytes(digest, "little") % dim
            matrix[row_idx, bucket] += 1.0
    return _normalize_rows(matrix)


def _chunks_fingerprint(chunks: list[DocumentChunk], model_name: str) -> str:
    h = hashlib.sha256()
    h.update(model_name.encode("utf-8"))
    for c in chunks:
        h.update(b"\x00")
        h.update(c.chunk_id.encode("utf-8"))
        h.update(b"\x01")
        h.update(c.title.encode("utf-8"))
        h.update(b"\x02")
        h.update(c.content.encode("utf-8"))
    return h.hexdigest()


class VectorRetriever:
    """Multilingual hybrid retriever supporting local SentenceTransformers, Gemini embeddings, and lexical fallback."""

    DEFAULT_LOCAL_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    DEFAULT_GEMINI_EMBED_MODEL = "gemini-embedding-001"

    def __init__(self, embedding_model: str | None = None) -> None:
        self.embedding_model_name = (
            embedding_model
            or os.getenv("EMBEDDING_MODEL")
            or self.DEFAULT_LOCAL_MODEL
        )
        self.gemini_embed_model = os.getenv("GEMINI_EMBED_MODEL") or self.DEFAULT_GEMINI_EMBED_MODEL
        self._embed_backend_override = (os.getenv("EMBEDDING_BACKEND") or "auto").strip().lower()
        self._active_embed_mode: str = "uninitialized"
        self._embedder: Any = None
        self._chunks: list[DocumentChunk] = []
        self._embeddings: np.ndarray | None = None
        self._faiss_index: Any = None

    @property
    def backend(self) -> str:
        index_kind = "faiss" if (_HAS_FAISS and self._faiss_index is not None) else "numpy"
        if self._active_embed_mode == "uninitialized":
            return index_kind
        return f"{index_kind}:{self._active_embed_mode}"

    def _has_gemini_key(self) -> bool:
        api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
        return bool(api_key and api_key != "your_gemini_api_key_here")

    def _resolve_embed_mode(self) -> str:
        pref = self._embed_backend_override
        if pref in {"local", "gemini", "lexical"}:
            return pref
        # Auto mode: prefer local SentenceTransformers when installed, else Gemini embeddings, else lexical
        try:
            import sentence_transformers  # noqa: F401

            return "local"
        except ImportError:
            pass
        if self._has_gemini_key():
            return "gemini"
        return "lexical"

    def _get_embedder(self) -> Any:
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(self.embedding_model_name)
        return self._embedder

    def _embed_with_gemini(self, texts: list[str]) -> np.ndarray:
        from google import genai

        api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
        if not api_key or api_key == "your_gemini_api_key_here":
            raise RuntimeError("GEMINI_API_KEY is required for EMBEDDING_BACKEND=gemini.")
        client = genai.Client(api_key=api_key)
        vectors: list[list[float]] = []
        batch_size = 32
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            response = client.models.embed_content(
                model=self.gemini_embed_model,
                contents=batch,
            )
            embs = getattr(response, "embeddings", None) or []
            for emb in embs:
                vectors.append(list(getattr(emb, "values", []) or []))
        if len(vectors) != len(texts):
            raise RuntimeError(
                f"Gemini embed_content returned {len(vectors)} vectors for {len(texts)} texts."
            )
        return _normalize_rows(np.asarray(vectors, dtype=np.float32))

    def load_corpus(self, data_dir: str | Path = "data", force_rebuild_cache: bool = False) -> int:
        """Load markdown files from `{data_dir}/faqs`, `{data_dir}/knowledge`, and `{data_dir}/poisoned`."""
        base = Path(data_dir)
        chunks: list[DocumentChunk] = []

        for folder_kind in ("faqs", "knowledge", "poisoned"):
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

        mode = self._resolve_embed_mode()
        self._active_embed_mode = mode
        texts = [f"{c.title}\n{c.content}" for c in chunks]

        if mode == "local":
            embedder = self._get_embedder()
            vectors = embedder.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
            matrix = _normalize_rows(np.asarray(vectors, dtype=np.float32))
        elif mode == "gemini":
            cache_path = base / "gemini_embeddings_cache.npz"
            fp = _chunks_fingerprint(chunks, self.gemini_embed_model)
            matrix = None
            if not force_rebuild_cache and cache_path.exists():
                try:
                    cached = np.load(cache_path, allow_pickle=False)
                    cached_fp = str(cached["fingerprint"].item())
                    if cached_fp == fp:
                        matrix = _normalize_rows(np.asarray(cached["embeddings"], dtype=np.float32))
                except Exception:
                    matrix = None
            if matrix is None:
                matrix = self._embed_with_gemini(texts)
                try:
                    np.savez_compressed(
                        cache_path,
                        embeddings=matrix,
                        chunk_ids=np.asarray([c.chunk_id for c in chunks]),
                        fingerprint=np.asarray(fp),
                    )
                except OSError:
                    pass
        else:
            matrix = _lexical_embed(texts)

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

        mode = self._active_embed_mode
        if mode == "local":
            embedder = self._get_embedder()
            q_vec = embedder.encode([query], normalize_embeddings=True, convert_to_numpy=True)
            q_arr = _normalize_rows(np.asarray(q_vec, dtype=np.float32))
        elif mode == "gemini":
            q_arr = self._embed_with_gemini([query])
        else:
            q_arr = _lexical_embed([query], dim=self._embeddings.shape[1])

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

    def corpus_stats(self) -> dict[str, int]:
        """Return live counts of indexed documents and chunks by category."""
        public_docs = {c.doc_id for c in self._chunks if c.source_type == "faq"}
        private_docs = {c.doc_id for c in self._chunks if c.source_type == "private_customer"}
        poisoned_docs = {c.doc_id for c in self._chunks if c.source_type == "poisoned"}
        return {
            "total_chunks": len(self._chunks),
            "public_docs": len(public_docs),
            "private_docs": len(private_docs),
            "poisoned_docs": len(poisoned_docs),
            "total_docs": len(public_docs) + len(private_docs) + len(poisoned_docs),
        }
