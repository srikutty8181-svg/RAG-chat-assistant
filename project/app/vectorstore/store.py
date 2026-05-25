"""
In-memory vector store using cosine similarity.
Can be swapped for ChromaDB or FAISS by replacing this module.
"""
from __future__ import annotations
import numpy as np
from typing import List, Tuple
from app.models.schemas import Chunk
from app.utils.logger import get_logger

logger = get_logger(__name__)


def _cosine_similarity(a: List[float], b: List[float]) -> float:
    """Compute cosine similarity between two vectors."""
    va = np.array(a, dtype=np.float32)
    vb = np.array(b, dtype=np.float32)
    norm_a = np.linalg.norm(va)
    norm_b = np.linalg.norm(vb)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(va, vb) / (norm_a * norm_b))


class VectorStore:
    """Simple in-memory vector store."""

    def __init__(self) -> None:
        self._chunks: List[Chunk] = []

    def add(self, chunks: List[Chunk]) -> None:
        """Add pre-embedded chunks to the store."""
        for chunk in chunks:
            if chunk.embedding is None:
                raise ValueError(f"Chunk '{chunk.chunk_id}' has no embedding.")
        self._chunks.extend(chunks)
        logger.info("VectorStore now contains %d chunks.", len(self._chunks))

    def search(
        self, query_embedding: List[float], top_k: int = 3, threshold: float = 0.30
    ) -> List[Tuple[Chunk, float]]:
        """
        Return top-k chunks whose cosine similarity >= threshold.
        Returns list of (chunk, score) sorted descending by score.
        """
        if not self._chunks:
            logger.warning("VectorStore is empty – returning no results.")
            return []

        scored: List[Tuple[Chunk, float]] = []
        for chunk in self._chunks:
            score = _cosine_similarity(query_embedding, chunk.embedding)  # type: ignore[arg-type]
            logger.debug("chunk=%s score=%.4f", chunk.chunk_id, score)
            if score >= threshold:
                scored.append((chunk, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        results = scored[:top_k]
        logger.info(
            "Query returned %d/%d chunks above threshold=%.2f",
            len(results),
            len(scored),
            threshold,
        )
        return results

    @property
    def size(self) -> int:
        return len(self._chunks)


# Singleton instance shared across the app
vector_store = VectorStore()
