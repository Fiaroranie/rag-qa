import logging

import chromadb
import numpy as np
from chromadb import EmbeddingFunction, Embeddings
from sklearn.feature_extraction.text import HashingVectorizer

from config import Config
from models import DocumentChunk

logger = logging.getLogger(__name__)


class _HashEmbedFn(EmbeddingFunction):
    """Offline embedding via sklearn HashingVectorizer — no model download needed."""

    def __init__(self, n_features: int = 512) -> None:
        self._vec = HashingVectorizer(n_features=n_features, norm="l2", alternate_sign=False)

    def __call__(self, input: list[str]) -> Embeddings:
        return self._vec.transform(input).toarray().tolist()


class VectorStore:
    def __init__(self) -> None:
        self.client = chromadb.PersistentClient(path=Config.DB_DIR)
        self.embed_fn = _HashEmbedFn()
        self.collection = self.client.get_or_create_collection(
            name="documents",
            embedding_function=self.embed_fn,
        )
        logger.info(f"[VectorStore] Loaded. Total chunks: {self.collection.count()}")

    def add(self, chunks: list[DocumentChunk]) -> None:
        if not chunks:
            return

        self.collection.add(
            ids=[c.chunk_id for c in chunks],
            documents=[c.content for c in chunks],
            metadatas=[{"source": c.source} for c in chunks],
        )
        logger.info(f"[VectorStore] Added {len(chunks)} chunks. Total: {self.collection.count()}")

    def query(self, question: str) -> list[DocumentChunk]:
        results = self.collection.query(
            query_texts=[question],
            n_results=min(Config.TOP_K, self.collection.count()),
        )

        chunks = []
        for content, metadata, chunk_id in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["ids"][0],
        ):
            chunks.append(
                DocumentChunk(
                    content=content,
                    source=metadata["source"],
                    chunk_id=chunk_id,
                )
            )

        logger.info(f"[VectorStore] Retrieved {len(chunks)} chunks for: {question[:50]}...")
        return chunks

    def count(self) -> int:
        return self.collection.count()

    def reset(self) -> None:
        self.client.delete_collection("documents")
        self.collection = self.client.get_or_create_collection(
            name="documents",
            embedding_function=self.embed_fn,
        )
        logger.info("[VectorStore] Database cleared.")
