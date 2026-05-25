"""
Embedding service – supports OpenAI and Gemini.
Extend by adding more providers below.
"""
from __future__ import annotations
from typing import List
import httpx
from app.utils.config import get_settings
from app.utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()


async def get_embedding(text: str) -> List[float]:
    """Return a float vector for the given text."""
    provider = settings.EMBEDDING_PROVIDER.lower()
    if provider == "openai":
        return await _openai_embed(text)
    elif provider == "gemini":
        return await _gemini_embed(text)
    else:
        raise ValueError(f"Unsupported embedding provider: {provider}")


# ── OpenAI ────────────────────────────────────────────────────────────────────

async def _openai_embed(text: str) -> List[float]:
    url = "https://api.openai.com/v1/embeddings"
    headers = {
        "Authorization": f"Bearer {settings.OPENAI_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {"input": text, "model": "text-embedding-3-small"}
    async with httpx.AsyncClient(timeout=30) as client:
        resp = client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()
    return data["data"][0]["embedding"]


# ── Gemini ────────────────────────────────────────────────────────────────────

async def _gemini_embed(text: str) -> List[float]:
    api_key = settings.GEMINI_API_KEY
    model = "models/text-embedding-004"
    url = f"https://generativelanguage.googleapis.com/v1beta/{model}:embedContent?key={api_key}"
    payload = {
        "model": model,
        "content": {"parts": [{"text": text}]},
    }
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post(url, json=payload)
        resp.raise_for_status()
        data = resp.json()
    return data["embedding"]["values"]
