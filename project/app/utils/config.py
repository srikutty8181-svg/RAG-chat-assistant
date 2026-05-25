from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    # LLM
    LLM_PROVIDER: str = "claude"
    OPENAI_API_KEY: str = ""
    GEMINI_API_KEY: str = ""
    CLAUDE_API_KEY: str = ""
    MISTRAL_API_KEY: str = ""

    # Embeddings
    EMBEDDING_PROVIDER: str = "gemini"

    # RAG
    TOP_K: int = 3
    SIMILARITY_THRESHOLD: float = 0.30
    CHUNK_SIZE: int = 400
    CHUNK_OVERLAP: int = 50

    # Conversation
    MAX_HISTORY_PAIRS: int = 4

    # Security
    SECRET_KEY: str = "change-me"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60

    class Config:
        env_file = ".env"
        extra = "ignore"


@lru_cache()
def get_settings() -> Settings:
    return Settings()
