"""
LLM service – supports OpenAI, Gemini, Claude, Mistral.
All providers return (reply_text, tokens_used_or_None).
"""
from __future__ import annotations
from typing import Tuple, Optional
import httpx
from app.utils.config import get_settings
from app.utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()

_TIMEOUT = 60


async def call_llm(prompt: str) -> Tuple[str, Optional[int]]:
    """Route to the configured LLM provider. Returns (text, tokens)."""
    provider = settings.LLM_PROVIDER.lower()
    try:
        if provider == "openai":
            return await _openai(prompt)
        elif provider == "gemini":
            return await _gemini(prompt)
        elif provider == "claude":
            return await _claude(prompt)
        elif provider == "mistral":
            return await _mistral(prompt)
        else:
            raise ValueError(f"Unsupported LLM provider: {provider}")
    except httpx.TimeoutException:
        logger.error("LLM request timed out.")
        raise RuntimeError("LLM request timed out. Please try again.")
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        if status == 401:
            raise RuntimeError("Invalid API key. Check your .env file.")
        elif status == 429:
            raise RuntimeError("Rate limit exceeded. Please wait and retry.")
        else:
            logger.error("LLM HTTP error %d: %s", status, exc.response.text)
            raise RuntimeError(f"LLM returned HTTP {status}.")


# ── OpenAI ────────────────────────────────────────────────────────────────────

async def _openai(prompt: str) -> Tuple[str, int]:
    async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
        resp = await client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {settings.OPENAI_API_KEY}"},
            json={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
                "max_tokens": 512,
            },
        )
        resp.raise_for_status()
    data = resp.json()
    text = data["choices"][0]["message"]["content"]
    tokens = data["usage"]["total_tokens"]
    logger.info("OpenAI tokens used: %d", tokens)
    return text, tokens


# ── Gemini ────────────────────────────────────────────────────────────────────

async def _gemini(prompt: str) -> Tuple[str, Optional[int]]:
    api_key = settings.GEMINI_API_KEY
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={api_key}"
    async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
        resp = await client.post(
            url,
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.2, "maxOutputTokens": 512},
            },
        )
        resp.raise_for_status()
    data = resp.json()
    text = data["candidates"][0]["content"]["parts"][0]["text"]
    tokens = data.get("usageMetadata", {}).get("totalTokenCount")
    logger.info("Gemini tokens used: %s", tokens)
    return text, tokens


# ── Claude ────────────────────────────────────────────────────────────────────

async def _claude(prompt: str) -> Tuple[str, int]:
    async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
        resp = await client.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": settings.CLAUDE_API_KEY,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": "claude-haiku-4-5-20251001",
                "max_tokens": 512,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
            },
        )
        resp.raise_for_status()
    data = resp.json()
    text = data["content"][0]["text"]
    tokens = data["usage"]["input_tokens"] + data["usage"]["output_tokens"]
    logger.info("Claude tokens used: %d", tokens)
    return text, tokens


# ── Mistral ───────────────────────────────────────────────────────────────────

async def _mistral(prompt: str) -> Tuple[str, int]:
    async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
        resp = await client.post(
            "https://api.mistral.ai/v1/chat/completions",
            headers={"Authorization": f"Bearer {settings.MISTRAL_API_KEY}"},
            json={
                "model": "mistral-small-latest",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
                "max_tokens": 512,
            },
        )
        resp.raise_for_status()
    data = resp.json()
    text = data["choices"][0]["message"]["content"]
    tokens = data["usage"]["total_tokens"]
    logger.info("Mistral tokens used: %d", tokens)
    return text, tokens
