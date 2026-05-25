"""
Indexing pipeline:
  1. Load docs.json
  2. Chunk each document
  3. Embed each chunk
  4. Store in VectorStore
"""
from __future__ import annotations
import json
import re
from typing import List
from app.models.schemas import Document, Chunk
from app.services.embedding_service import get_embedding
from app.vectorstore.store import vector_store
from app.utils.config import get_settings
from app.utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()


def _chunk_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    """
    Split text into overlapping word-based chunks.
    chunk_size and overlap are measured in approximate tokens (words).
    """
    words = text.split()
    chunks: List[str] = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start += chunk_size - overlap
    return chunks


async def index_documents(docs_path: str = "docs.json") -> int:
    """Load, chunk, embed, and store all documents. Returns chunk count."""
    with open(docs_path, "r", encoding="utf-8") as f:
        raw_docs = json.load(f)

    documents = [Document(**d) for d in raw_docs]
    logger.info("Loaded %d documents from %s", len(documents), docs_path)

    all_chunks: List[Chunk] = []
    for doc in documents:
        text_chunks = _chunk_text(
            doc.content, settings.CHUNK_SIZE, settings.CHUNK_OVERLAP
        )
        for idx, chunk_text in enumerate(text_chunks):
            chunk_id = f"{re.sub(r'[^a-z0-9]', '_', doc.title.lower())}_{idx}"
            embedding = await get_embedding(chunk_text)
            chunk = Chunk(
                chunk_id=chunk_id,
                title=doc.title,
                content=chunk_text,
                source=doc.title,
                embedding=embedding,
            )
            all_chunks.append(chunk)
            logger.info("Indexed chunk: %s", chunk_id)

    vector_store.add(all_chunks)
    logger.info("Indexing complete. Total chunks: %d", len(all_chunks))
    return len(all_chunks)
