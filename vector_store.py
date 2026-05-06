import logging

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import Config
from models import DocumentChunk

logger = logging.getLogger(__name__)


class VectorStore:
    def __init__(self) -> None:
        self._vec = HashingVectorizer(n_features=512, norm="l2", alternate_sign=False)
        self._chunks: list[DocumentChunk] = []
        self._embeddings: np.ndarray | None = None
        logger.info("[VectorStore] Initialized in-memory store.")

    def _embed(self, texts: list[str]) -> np.ndarray:
        return self._vec.transform(texts).toarray().astype(np.float32)

    def add(self, chunks: list[DocumentChunk]) -> None:
        if not chunks:
            return
        new_emb = self._embed([c.content for c in chunks])
        if self._embeddings is None:
            self._embeddings = new_emb
        else:
            self._embeddings = np.vstack([self._embeddings, new_emb])
        self._chunks.extend(chunks)
        logger.info(f"[VectorStore] Added {len(chunks)} chunks. Total: {len(self._chunks)}")

    def query(self, question: str) -> list[DocumentChunk]:
        if not self._chunks:
            return []
        q_emb = self._embed([question])
        scores = cosine_similarity(q_emb, self._embeddings)[0]
        top_k = min(Config.TOP_K, len(self._chunks))
        top_idx = np.argsort(scores)[::-1][:top_k]
        chunks = [self._chunks[i] for i in top_idx]
        logger.info(f"[VectorStore] Retrieved {len(chunks)} chunks for: {question[:50]}...")
        return chunks

    def count(self) -> int:
        return len(self._chunks)

    def reset(self) -> None:
        self._chunks = []
        self._embeddings = None
        logger.info("[VectorStore] Store cleared.")
