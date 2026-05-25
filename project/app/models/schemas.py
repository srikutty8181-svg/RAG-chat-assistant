from pydantic import BaseModel, Field
from typing import Optional, List


# ── Chat ─────────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    sessionId: str = Field(..., min_length=1, description="Unique session identifier")
    message: str = Field(..., min_length=1, description="User's message")


class ChatResponse(BaseModel):
    reply: str
    tokensUsed: Optional[int] = None
    retrievedChunks: int = 0


class ErrorResponse(BaseModel):
    error: str


# ── Documents ────────────────────────────────────────────────────────────────

class Document(BaseModel):
    title: str
    content: str


class Chunk(BaseModel):
    chunk_id: str
    title: str
    content: str
    source: str
    embedding: Optional[List[float]] = None


# ── Auth (bonus) ─────────────────────────────────────────────────────────────

class UserCreate(BaseModel):
    username: str = Field(..., min_length=3)
    password: str = Field(..., min_length=6)


class UserLogin(BaseModel):
    username: str
    password: str


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"


# ── Health ────────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    chunks_indexed: int
    llm_provider: str
    embedding_provider: str
