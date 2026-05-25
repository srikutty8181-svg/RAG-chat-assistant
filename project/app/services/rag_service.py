"""
RAG orchestration:
  1. Embed the query
  2. Retrieve top-K chunks via cosine similarity
  3. Build prompt (context + history + question)
  4. Call LLM
  5. Return reply
"""
from __future__ import annotations
from typing import Tuple, Optional
from app.services.embedding_service import get_embedding
from app.services.llm_service import call_llm
from app.services.session_service import format_history_for_prompt, add_exchange
from app.vectorstore.store import vector_store
from app.prompts.templates import build_prompt, FALLBACK_RESPONSE
from app.utils.config import get_settings
from app.utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()


async def answer_question(
    session_id: str, question: str
) -> Tuple[str, Optional[int], int]:
    """
    Returns (reply, tokens_used, num_retrieved_chunks).
    """
    # 1. Embed the user query
    query_embedding = await get_embedding(question)

    # 2. Vector search
    results = vector_store.search(
        query_embedding,
        top_k=settings.TOP_K,
        threshold=settings.SIMILARITY_THRESHOLD,
    )

    # Log similarity scores
    for chunk, score in results:
        logger.info("Retrieved: chunk_id=%s score=%.4f", chunk.chunk_id, score)

    # 3. Grounding check
    if not results:
        logger.warning("No chunks above threshold for query: %s", question[:80])
        return FALLBACK_RESPONSE, None, 0

    # 4. Build context string
    context_parts = []
    for chunk, score in results:
        context_parts.append(
            f"[Source: {chunk.source} | Score: {score:.3f}]\n{chunk.content}"
        )
    context = "\n\n---\n\n".join(context_parts)

    # 5. Get conversation history
    history = format_history_for_prompt(session_id)

    # 6. Build prompt
    prompt = build_prompt(context=context, history=history, question=question)
    logger.info("Prompt length: %d chars", len(prompt))

    # 7. Call LLM
    reply, tokens = await call_llm(prompt)

    # 8. Persist exchange
    add_exchange(session_id, question, reply)

    return reply, tokens, len(results)
