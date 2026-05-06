import logging

import chromadb
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

from config import Config
from models import DocumentChunk

logger = logging.getLogger(__name__)


class VectorStore:
    def __init__(self) -> None:
        try:
            self.client = chromadb.PersistentClient(path=Config.DB_DIR)
        except Exception:
            self.client = chromadb.EphemeralClient()
        self._vec = HashingVectorizer(n_features=512, norm="l2", alternate_sign=False)
        self.collection = self.client.get_or_create_collection(name="documents")
        logger.info(f"[VectorStore] Loaded. Total chunks: {self.collection.count()}")

    def _embed(self, texts: list[str]) -> list[list[float]]:
        return self._vec.transform(texts).toarray().tolist()

    def add(self, chunks: list[DocumentChunk]) -> None:
        if not chunks:
            return
        texts = [c.content for c in chunks]
        self.collection.add(
            ids=[c.chunk_id for c in chunks],
            embeddings=self._embed(texts),
            documents=texts,
            metadatas=[{"source": c.source} for c in chunks],
        )
        logger.info(f"[VectorStore] Added {len(chunks)} chunks. Total: {self.collection.count()}")

    def query(self, question: str) -> list[DocumentChunk]:
        results = self.collection.query(
            query_embeddings=self._embed([question]),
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
        self.collection = self.client.get_or_create_collection(name="documents")
        logger.info("[VectorStore] Database cleared.")
