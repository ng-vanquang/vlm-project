"""
vector_store.py – Lightweight in-memory vector store backed by FAISS.

Stores the raw text extracted from the document so the QA Agent can do
semantic similarity search over it when answering natural-language questions.

Requires:
  pip install faiss-cpu sentence-transformers
"""

from __future__ import annotations

import logging
from typing import List, Optional

import numpy as np

from config import EMBEDDING_MODEL, VECTOR_STORE_TOP_K

logger = logging.getLogger(__name__)


def _get_encoder():
    """Lazy-load the sentence-transformer model to avoid startup overhead."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBEDDING_MODEL)


class VectorStore:
    """
    Simple FAISS flat-index vector store for document text chunks.

    Usage
    -----
    store = VectorStore()
    store.add_texts(["chunk one", "chunk two", ...])
    results = store.search("What is the invoice total?")
    """

    def __init__(self) -> None:
        self._encoder = None
        self._index   = None
        self._texts:  List[str] = []

    # ── Encoder (lazy) ──────────────────────────────────────────────────────

    @property
    def encoder(self):
        if self._encoder is None:
            self._encoder = _get_encoder()
        return self._encoder

    # ── Index building ───────────────────────────────────────────────────────

    def add_texts(self, texts: List[str]) -> None:
        """
        Embed *texts* and add them to the FAISS index.
        Can be called multiple times to incrementally add more chunks.
        """
        import faiss

        if not texts:
            return

        embeddings = self.encoder.encode(texts, show_progress_bar=False)
        embeddings = embeddings.astype(np.float32)

        if self._index is None:
            dim = embeddings.shape[1]
            self._index = faiss.IndexFlatL2(dim)
            logger.debug("Created FAISS index with dim=%d", dim)

        self._index.add(embeddings)
        self._texts.extend(texts)
        logger.info("VectorStore: added %d chunks (total=%d).", len(texts), len(self._texts))

    # ── Querying ─────────────────────────────────────────────────────────────

    def search(self, query: str, top_k: int = VECTOR_STORE_TOP_K) -> List[str]:
        """
        Return the *top_k* most similar text chunks to *query*.
        Returns an empty list if the store is empty.
        """
        if self._index is None or len(self._texts) == 0:
            return []

        q_embedding = self.encoder.encode([query], show_progress_bar=False).astype(np.float32)
        k = min(top_k, len(self._texts))
        _, indices = self._index.search(q_embedding, k)

        results = [self._texts[i] for i in indices[0] if i < len(self._texts)]
        logger.debug("VectorStore: query='%s' → %d results.", query[:60], len(results))
        return results


# ── Module-level convenience functions (used by qa_agent) ────────────────────

def build_from_extraction(raw_text: Optional[str]) -> Optional[VectorStore]:
    """
    Build a VectorStore from the raw OCR text produced by the extractor.
    Splits text into overlapping 200-word chunks.

    Returns None if *raw_text* is empty.
    """
    if not raw_text or not raw_text.strip():
        return None

    words   = raw_text.split()
    chunk_size   = 200
    chunk_overlap = 50
    chunks  = []

    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start += chunk_size - chunk_overlap

    store = VectorStore()
    store.add_texts(chunks)
    return store


def similarity_search(store: VectorStore, query: str) -> List[str]:
    """Convenience wrapper around VectorStore.search for use in agents.py."""
    return store.search(query)
